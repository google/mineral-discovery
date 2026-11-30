# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NASA EMIT OPeNDAP DAP4 server-side subsetting client (zero full downloads)."""

from collections.abc import Iterator
import contextlib
import dataclasses
import json
import logging
import math
import os
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import xml.etree.ElementTree as ET

from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.emit import spectrum
import netCDF4
import numpy as np
import requests

logger = logging.getLogger(__name__)

_CMR_GRANULES_URL = 'https://cmr.earthdata.nasa.gov/search/granules.json'
_OPENDAP_RFL_BASE = (
    'https://opendap.earthdata.nasa.gov/collections/C2408750690-LPCLOUD/'
    'granules/'
)
_OPENDAP_MIN_BASE = (
    'https://opendap.earthdata.nasa.gov/collections/C2408034484-LPCLOUD/'
    'granules/'
)
_USER_AGENT = 'mineral-discovery-emit/0.1'
_HTTP_TIMEOUT_S = 35.0
_MAX_ATTEMPTS = 4


@dataclasses.dataclass(frozen=True)
class EmitGranuleGeometry:
  """Parsed geotransform and array extents from an EMIT OPeNDAP .dmr.xml."""

  lon0: float
  dlon: float
  lat0: float
  dlat: float
  ortho_y: int
  ortho_x: int
  downtrack: int
  crosstrack: int


def load_earthdata_token(token_file: str = '') -> str:
  """Loads a NASA Earthdata bearer token without logging its contents."""
  env_token = os.environ.get('EARTHDATA_TOKEN', '').strip()
  if not token_file and env_token:
    return env_token
  path = os.path.expanduser(token_file or '~/.earthdata_token')
  if not os.path.isfile(path):
    raise ValueError(
        f'NASA Earthdata token file not found at {path}. Sign up for a free '
        'NASA Earthdata account at https://urs.earthdata.nasa.gov/users/new, '
        'then generate a bearer token at '
        'https://urs.earthdata.nasa.gov/users/<user_id>/user_tokens '
        'and set EARTHDATA_TOKEN or save it to ~/.earthdata_token.'
    )
  with open(path, encoding='utf-8') as f:
    token = f.read().strip()
  if not token:
    raise ValueError(f'NASA Earthdata token file at {path} is empty.')
  return token


def parse_dmr_geometry(dmr_xml: bytes) -> EmitGranuleGeometry:
  """Parses geotransform and grid dimensions from an EMIT OPeNDAP DMR XML."""
  root = ET.fromstring(dmr_xml)
  dims: dict[str, int] = {}
  for elem in root.findall('.//{*}Dimension'):
    name = elem.attrib.get('name', '')
    size_str = elem.attrib.get('size', '')
    if name and size_str.isdigit():
      dims[name] = int(size_str)

  gt_vals: list[float] = []
  for attr in root.findall(".//{*}Attribute[@name='geotransform']"):
    for val in attr.findall('{*}Value'):
      if val.text:
        gt_vals.append(float(val.text))
    if len(gt_vals) >= 6:
      break
  if len(gt_vals) < 6:
    raise ValueError('EMIT DMR XML missing 6-element geotransform attribute.')

  return EmitGranuleGeometry(
      lon0=gt_vals[0],
      dlon=gt_vals[1],
      lat0=gt_vals[3],
      dlat=gt_vals[5],
      ortho_y=dims['ortho_y'],
      ortho_x=dims['ortho_x'],
      downtrack=dims['downtrack'],
      crosstrack=dims['crosstrack'],
  )


def decode_nc_string(value: Any) -> str:
  """Decodes a NetCDF4 scalar string or 1D fixed-length S1 char array."""
  if isinstance(value, str):
    return value.strip('\x00 ').strip()
  if isinstance(value, (bytes, bytearray, np.bytes_)):
    return bytes(value).decode('utf-8', errors='replace').strip('\x00 ').strip()
  if isinstance(value, np.ndarray):
    arr = np.ma.getdata(value) if np.ma.isMaskedArray(value) else value
    if arr.dtype.kind == 'S':
      raw = b''.join(bytes(c) for c in arr.ravel())
      return raw.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()
    if arr.ndim == 0:
      return decode_nc_string(arr.item())
  return str(value).strip()


class EmitOpendapClient:
  """Authenticated NASA EMIT OPeNDAP subsetting client."""

  def __init__(
      self,
      bearer_token: str,
      seasons: SeasonSchedule = SeasonSchedule(),
  ) -> None:
    self._seasons = seasons
    self._session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=12, pool_maxsize=12
    )
    self._session.mount('https://', adapter)
    self._session.headers.update({
        'Authorization': f'Bearer {bearer_token}',
        'User-Agent': _USER_AGENT,
    })
    self._cmr_session = requests.Session()
    self._cmr_session.headers.update({'User-Agent': _USER_AGENT})
    self._geom_cache: dict[str, EmitGranuleGeometry] = {}
    self._bad_granules: set[str] = set()
    self._mineral_map: dict[int, str] | None = None
    self._lock = threading.Lock()
    self._nc_lock = threading.Lock()

  @contextlib.contextmanager
  def _open_nc_bytes(self, raw: bytes) -> Iterator[Any]:
    with self._nc_lock:
      with tempfile.NamedTemporaryFile(suffix='.nc') as tmp:
        tmp.write(raw)
        tmp.flush()
        with netCDF4.Dataset(tmp.name, 'r') as ds:
          yield ds

  def _get_bytes(self, url: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
      try:
        resp = self._session.get(url, timeout=_HTTP_TIMEOUT_S)
        resp.raise_for_status()
        return resp.content
      except requests.HTTPError as err:
        last_err = err
        status_code = (
            err.response.status_code if err.response is not None else 0
        )
        if 400 <= status_code < 500 and status_code != 429:
          raise
        if attempt + 1 < _MAX_ATTEMPTS:
          time.sleep(0.5 * (2**attempt))
      except requests.RequestException as err:
        last_err = err
        if attempt + 1 < _MAX_ATTEMPTS:
          time.sleep(0.5 * (2**attempt))
    assert last_err is not None
    raise last_err

  def _fetch_dap_nc4(self, base_url: str, constraint_expr: str) -> bytes:
    encoded = urllib.parse.quote(constraint_expr, safe='')
    return self._get_bytes(f'{base_url}.dap.nc4?dap4.ce={encoded}')

  def _get_geometry(self, granule_id: str) -> EmitGranuleGeometry:
    with self._lock:
      if granule_id in self._bad_granules:
        raise ValueError(
            f'Granule {granule_id} previously unavailable on OPeNDAP.'
        )
      cached = self._geom_cache.get(granule_id)
      if cached is not None:
        return cached
    try:
      xml_bytes = self._get_bytes(f'{_OPENDAP_RFL_BASE}{granule_id}.dmr.xml')
    except requests.HTTPError as err:
      if err.response is not None and err.response.status_code == 404:
        with self._lock:
          self._bad_granules.add(granule_id)
      raise
    geom = parse_dmr_geometry(xml_bytes)
    with self._lock:
      self._geom_cache[granule_id] = geom
    return geom

  def _get_mineral_map(self, min_granule_id: str) -> dict[int, str]:
    with self._lock:
      if self._mineral_map is not None:
        return self._mineral_map
    raw = self._fetch_dap_nc4(
        f'{_OPENDAP_MIN_BASE}{min_granule_id}',
        '/mineral_metadata/index[0:1:293];/mineral_metadata/name[0:1:293]',
    )
    with self._open_nc_bytes(raw) as ds:
      meta_grp = ds.groups['mineral_metadata']
      indices = np.asarray(meta_grp.variables['index'][:], dtype=np.int64)
      name_var = meta_grp.variables['name']
      name_var.set_auto_mask(False)
      raw_names = name_var[:]
      mineral_map = {
          int(idx): decode_nc_string(raw_name)
          for idx, raw_name in zip(indices, raw_names, strict=True)
      }
    with self._lock:
      self._mineral_map = mineral_map
    return mineral_map

  def _query_granules(
      self, lon: float, lat: float, limit: int = 100
  ) -> list[tuple[str, str]]:
    """Queries CMR for EMITL2ARFL granules ordered by configured dry seasons."""
    bbox = (
        f'{lon - 0.02:.4f},{lat - 0.02:.4f},{lon + 0.02:.4f},{lat + 0.02:.4f}'
    )
    try:
      resp = self._cmr_session.get(
          _CMR_GRANULES_URL,
          params={
              'collection_concept_id': 'C2408750690-LPCLOUD',
              'bounding_box': bbox,
              'page_size': str(limit),
          },
          timeout=20.0,
      )
      resp.raise_for_status()
      entries = resp.json().get('feed', {}).get('entry', [])
    except (requests.RequestException, json.JSONDecodeError) as err:
      logger.warning(
          'CMR EMIT search failed at (%.4f, %.4f): %s', lon, lat, err
      )
      return []

    parsed: list[tuple[int, str, str]] = []
    for entry in entries:
      title = str(entry.get('title', ''))
      dt = str(entry.get('time_start', ''))[:10]
      month = int(dt[5:7]) if len(dt) >= 7 and dt[5:7].isdigit() else 1
      prio = self._seasons.emit_month_priority(month)
      parsed.append((prio, title, dt))
    parsed.sort(key=lambda item: (item[0], item[2]))
    return [(title, dt) for _, title, dt in parsed]

  def verify_target(
      self,
      lon: float,
      lat: float,
      mineral_system: str,
      max_overpasses: int = 10,
  ) -> spectrum.EmitVerificationResult | None:
    """Fetches cleanest sunlit bare-rock EMIT 285-band + Tetracorder result."""
    granules = self._query_granules(lon, lat, limit=100)
    if not granules:
      return None

    best_fallback: spectrum.EmitVerificationResult | None = None
    best_valid_count = -1
    checked = 0

    for granule_id, acq_date in granules:
      if checked >= max_overpasses:
        break
      try:
        geom = self._get_geometry(granule_id)
        ox = int(round((lon - geom.lon0) / geom.dlon))
        oy = int(round((lat - geom.lat0) / geom.dlat))
        if not (0 <= ox < geom.ortho_x and 0 <= oy < geom.ortho_y):
          continue

        oy0, oy1 = max(0, oy - 1), min(geom.ortho_y - 1, oy + 1)
        ox0, ox1 = max(0, ox - 1), min(geom.ortho_x - 1, ox + 1)
        glt_ce = (
            f'/location/glt_x[{oy0}:1:{oy1}][{ox0}:1:{ox1}];'
            f'/location/glt_y[{oy0}:1:{oy1}][{ox0}:1:{ox1}]'
        )
        glt_raw = self._fetch_dap_nc4(
            f'{_OPENDAP_RFL_BASE}{granule_id}', glt_ce
        )
        with self._open_nc_bytes(glt_raw) as ds:
          loc = ds.groups['location']
          gx = np.asarray(loc.variables['glt_x'][:], dtype=np.int32)
          gy = np.asarray(loc.variables['glt_y'][:], dtype=np.int32)

        valid_glt = (gx > 0) & (gy > 0)
        if not np.any(valid_glt):
          continue
        checked += 1
        cy, cx = oy - oy0, ox - ox0
        if valid_glt[cy, cx]:
          col, row = int(gx[cy, cx]) - 1, int(gy[cy, cx]) - 1
        else:
          ys, xs = np.where(valid_glt)
          row, col = int(gy[ys[0], xs[0]]) - 1, int(gx[ys[0], xs[0]]) - 1

        r0_big, r1_big = max(0, row - 3), min(geom.downtrack - 1, row + 3)
        c0_big, c1_big = max(0, col - 3), min(geom.crosstrack - 1, col + 3)
        r0, r1 = max(0, row - 1), min(geom.downtrack - 1, row + 1)
        c0, c1 = max(0, col - 1), min(geom.crosstrack - 1, col + 1)
        rfl_ce = (
            f'/reflectance[{r0_big}:1:{r1_big}][{c0_big}:1:{c1_big}][0:1:284];'
            '/sensor_band_parameters/wavelengths[0:1:284];'
            '/sensor_band_parameters/good_wavelengths[0:1:284]'
        )
        rfl_raw = self._fetch_dap_nc4(
            f'{_OPENDAP_RFL_BASE}{granule_id}', rfl_ce
        )
        with self._open_nc_bytes(rfl_raw) as ds:
          cube_big = np.asarray(
              ds.variables['reflectance'][:], dtype=np.float64
          )
          sbp = ds.groups['sensor_band_parameters']
          wls = np.asarray(sbp.variables['wavelengths'][:], dtype=np.float64)
          good = np.asarray(
              sbp.variables['good_wavelengths'][:], dtype=np.int32
          )

        cube_big = np.where(
            (cube_big > -0.05) & (cube_big < 1.5), cube_big, np.nan
        )
        cr0, cr1 = r0 - r0_big, r1 - r0_big + 1
        cc0, cc1 = c0 - c0_big, c1 - c0_big + 1
        cube_core = cube_big[cr0:cr1, cc0:cc1, :]

        idx_665 = int(np.argmin(np.abs(wls - 665.0)))
        idx_865 = int(np.argmin(np.abs(wls - 865.0)))
        idx_1610 = int(np.argmin(np.abs(wls - 1610.0)))

        def _median_spectrum(px_2d: np.ndarray) -> np.ndarray:
          out_spec = np.full(px_2d.shape[1], np.nan, dtype=np.float64)
          for b_idx in range(px_2d.shape[1]):
            col_vals = px_2d[:, b_idx]
            fin = col_vals[np.isfinite(col_vals)]
            if fin.size > 0:
              out_spec[b_idx] = float(np.median(fin))
          return out_spec

        core_flat = cube_core.reshape(-1, cube_core.shape[-1])
        core_red, core_nir, core_swir = (
            core_flat[:, idx_665],
            core_flat[:, idx_865],
            core_flat[:, idx_1610],
        )
        core_ok = (
            np.isfinite(core_red)
            & np.isfinite(core_nir)
            & (core_red > 0.005)
            & (core_nir > 0.005)
        )
        core_sunlit = (
            core_ok
            & np.isfinite(core_swir)
            & (core_swir >= spectrum.MIN_SUNLIT_SWIR_CONTINUUM)
            & (core_nir >= spectrum.MIN_SUNLIT_VNIR_CONTINUUM)
        )
        if np.any(core_sunlit):
          core_ok = core_sunlit
        if np.any(core_ok):
          core_ndvi = np.full(core_flat.shape[0], np.inf, dtype=np.float64)
          core_ndvi[core_ok] = (
              core_nir[core_ok] - core_red[core_ok]
          ) / np.maximum(core_nir[core_ok] + core_red[core_ok], 1e-6)
          min_ndvi = float(np.min(core_ndvi[core_ok]))
          med_rfl = _median_spectrum(
              core_flat[core_ok & (core_ndvi <= min_ndvi + 0.08)]
          )
        else:
          med_rfl = _median_spectrum(core_flat)

        big_flat = cube_big.reshape(-1, cube_big.shape[-1])
        big_red, big_nir = big_flat[:, idx_665], big_flat[:, idx_865]
        big_ok = (
            np.isfinite(big_red)
            & np.isfinite(big_nir)
            & (big_red > 0.005)
            & (big_nir > 0.005)
        )
        local_veg_rfl: np.ndarray | None = None
        if np.any(big_ok):
          big_ndvi = np.full(big_flat.shape[0], -1.0, dtype=np.float64)
          big_ndvi[big_ok] = (big_nir[big_ok] - big_red[big_ok]) / np.maximum(
              big_nir[big_ok] + big_red[big_ok], 1e-6
          )
          veg_sel = big_ok & (big_ndvi >= 0.60)
          if int(np.sum(veg_sel)) >= 2:
            local_veg_rfl = _median_spectrum(big_flat[veg_sel])

        min_granule_id = granule_id.replace('EMIT_L2A_RFL_', 'EMIT_L2B_MIN_')
        g1_name, g1_depth, g2_name, g2_depth = 'None', 0.0, 'None', 0.0
        try:
          mineral_map = self._get_mineral_map(min_granule_id)
          min_ce = (
              f'/group_1_mineral_id[{r0}:1:{r1}][{c0}:1:{c1}];'
              f'/group_1_band_depth[{r0}:1:{r1}][{c0}:1:{c1}];'
              f'/group_2_mineral_id[{r0}:1:{r1}][{c0}:1:{c1}];'
              f'/group_2_band_depth[{r0}:1:{r1}][{c0}:1:{c1}]'
          )
          min_raw = self._fetch_dap_nc4(
              f'{_OPENDAP_MIN_BASE}{min_granule_id}', min_ce
          )
          with self._open_nc_bytes(min_raw) as ds:
            g1_ids = np.asarray(ds.variables['group_1_mineral_id'][:]).ravel()
            g1_dps = np.asarray(
                ds.variables['group_1_band_depth'][:], dtype=np.float64
            ).ravel()
            g2_ids = np.asarray(ds.variables['group_2_mineral_id'][:]).ravel()
            g2_dps = np.asarray(
                ds.variables['group_2_band_depth'][:], dtype=np.float64
            ).ravel()

          def _pick_dominant(
              ids: np.ndarray, depths: np.ndarray
          ) -> tuple[str, float]:
            best_n, best_d = 'None', 0.0
            for mid, dep in zip(ids, depths, strict=True):
              mid_i, dep_f = int(mid), float(dep)
              if (
                  mid_i in mineral_map
                  and math.isfinite(dep_f)
                  and 0.0 < dep_f < 1.5
                  and dep_f > best_d
              ):
                best_d, best_n = dep_f, mineral_map[mid_i]
            return best_n, best_d

          g1_name, g1_depth = _pick_dominant(g1_ids, g1_dps)
          g2_name, g2_depth = _pick_dominant(g2_ids, g2_dps)
        except (
            requests.RequestException,
            KeyError,
            OSError,
            ValueError,
        ) as err:
          logger.warning(
              'EMITL2BMIN unavailable for %s: %s', min_granule_id, err
          )

        result = spectrum.analyze_emit_spectrum(
            wavelengths_nm=wls,
            reflectance=med_rfl,
            good_wavelengths=good,
            mineral_system=mineral_system,
            jpl_group1_mineral=g1_name,
            jpl_group1_depth=g1_depth,
            jpl_group2_mineral=g2_name,
            jpl_group2_depth=g2_depth,
            granule_id=granule_id,
            acquisition_date=acq_date,
            overpasses_checked=checked,
            local_veg_reflectance=local_veg_rfl,
        )
        valid_bands = sum(1 for r in result.reflectance if r is not None)
        if (
            valid_bands >= 100
            and result.ndsi <= 0.25
            and result.ndvi <= 0.22
            and not result.is_shadow
        ):
          return result

        def _rank_key(
            r: spectrum.EmitVerificationResult, n_valid: int
        ) -> tuple[int, int, int, float, float]:
          return (
              1 if n_valid >= 100 else 0,
              1 if r.ndsi <= 0.25 else 0,
              0 if r.is_shadow else 1,
              (
                  -r.ndvi
                  if (r.ndsi <= 0.25 and not r.is_shadow)
                  else (r.swir_continuum + r.vnir_continuum)
              ),
              -r.ndsi,
          )

        if best_fallback is None or _rank_key(result, valid_bands) > _rank_key(
            best_fallback, best_valid_count
        ):
          best_fallback = result
          best_valid_count = valid_bands
      except (requests.RequestException, KeyError, OSError, ValueError) as err:
        logger.warning('Skipping EMIT granule %s: %s', granule_id, err)

    return best_fallback
