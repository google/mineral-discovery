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

"""Open STAC & NASA CMR fetchers for ALOS-2 L-band SAR, Sentinel-1, and EMIT."""

from collections.abc import Mapping
from concurrent import futures
import json
import logging
from typing import Any

from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.geo import cog
from mineral_discovery.geo import grid
from mineral_discovery.physics import sar as sar_physics
from mineral_discovery.sensors import base
import numpy as np
import requests

logger = logging.getLogger(__name__)


def query_nasa_emit_granules(
    session: requests.Session,
    lon: float,
    lat: float,
    radius_deg: float = 0.05,
    limit: int = 5,
) -> tuple[base.EmitGranuleRef, ...]:
  """Queries NASA CMR for open EMIT L2A 285-band granules covering (lon, lat)."""
  bbox_str = (
      f'{lon - radius_deg:.4f},{lat - radius_deg:.4f},'
      f'{lon + radius_deg:.4f},{lat + radius_deg:.4f}'
  )
  try:
    resp = session.get(
        base.NASA_CMR_GRANULES_URL,
        params={
            'short_name': 'EMITL2ARFL',
            'bounding_box': bbox_str,
            'page_size': str(limit),
            'sort_key': '-start_date',
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    entries = resp.json().get('feed', {}).get('entry', [])
  except (requests.RequestException, json.JSONDecodeError) as err:
    logger.warning(
        'NASA CMR EMIT lookup failed at (%.3f, %.3f): %s', lon, lat, err
    )
    return ()

  refs: list[base.EmitGranuleRef] = []
  for entry in entries:
    rfl_url = ''
    browse_url = ''
    for link in entry.get('links', []):
      href = str(link.get('href', ''))
      if 'EMIT_L2A_RFL_' in href and href.endswith('.nc'):
        rfl_url = href
      elif href.endswith('.png') or 'browse' in str(link.get('rel', '')):
        browse_url = href
    refs.append(
        base.EmitGranuleRef(
            granule_id=str(entry.get('title', '')),
            time_start=str(entry.get('time_start', '')),
            reflectance_url=rfl_url,
            browse_url=browse_url,
        )
    )
  return tuple(refs)


def query_nasa_nisar_granule_count(
    session: requests.Session,
    bbox: grid.GeoBBox,
) -> int:
  """Counts NASA-ISRO NISAR L2 GCOV granules over bbox via CMR."""
  bbox_str = (
      f'{bbox.lon_min:.4f},{bbox.lat_min:.4f},'
      f'{bbox.lon_max:.4f},{bbox.lat_max:.4f}'
  )
  try:
    resp = session.get(
        base.NASA_CMR_GRANULES_URL,
        params={
            'collection_concept_id': 'C3622241360-ASF',
            'bounding_box': bbox_str,
            'page_size': '1',
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    hits = resp.headers.get('CMR-Hits', '0')
    return int(hits) if hits.isdigit() else 0
  except (requests.RequestException, ValueError):
    return 0


def fetch_dual_frequency_sar(
    session: requests.Session,
    signer: base.MpcTokenSigner,
    bbox: grid.GeoBBox,
    pixel_size_m: float,
    seasons: SeasonSchedule = SeasonSchedule(),
    max_workers: int = 6,
) -> sar_physics.SarStack | None:
  """Fetches co-registered L-band (ALOS-2 PALSAR-2) + C-band (Sentinel-1 RTC)."""
  lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(bbox, pixel_size_m)
  h, w = lon_grid.shape

  l_items = base.stac_search(
      session,
      base.MPC_SEARCH_URL,
      {
          'collections': ['alos-palsar-mosaic'],
          'bbox': list(bbox.as_tuple()),
          'datetime': '2020-01-01T00:00:00Z/2023-12-31T23:59:59Z',
          'limit': 24,
      },
  )
  l_items.sort(
      key=lambda it: str(it.get('properties', {}).get('datetime', '')),
      reverse=True,
  )
  l_by_tile: dict[str, dict[str, Any]] = {}
  for it in l_items:
    tile_key = str(it.get('id', ''))[:7]
    if tile_key not in l_by_tile:
      l_by_tile[tile_key] = it
  selected_l = list(l_by_tile.values())
  if not selected_l:
    logger.warning('No ALOS PALSAR-2 L-band tiles found for %s', bbox)
    return None

  hh_mosaic = np.full((h, w), np.nan, dtype=np.float32)
  hv_mosaic = np.full((h, w), np.nan, dtype=np.float32)
  linci_mosaic = np.full((h, w), np.nan, dtype=np.float32)
  l_valid = np.zeros((h, w), dtype=bool)
  l_ids: list[str] = []

  def _load_palsar_tile(
      item: Mapping[str, Any],
  ) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_cf = str(item.get('properties', {}).get('cf', '-83.0')).split()[0]
    try:
      cf_db = -abs(float(raw_cf))
    except ValueError:
      cf_db = -83.0
    out_arrs: dict[str, np.ndarray] = {}
    for key, is_nearest, nd in (
        ('HH', False, 1.0),
        ('HV', False, 1.0),
        ('linci', False, 1.0),
        ('mask', True, 0.0),
    ):
      href, epsg, tf, _, _, _ = base.parse_asset_meta(item, key)
      out_arrs[key] = cog.read_cog_window(
          signer.sign_href(href, 'alos-palsar-mosaic'),
          lon_grid,
          lat_grid,
          desired_pixel_size_m=max(pixel_size_m, 25.0),
          stac_epsg=epsg,
          stac_transform=tf,
          nodata=nd,
          nearest=is_nearest,
          session=session,
      )
    hh_db = sar_physics.calibrate_palsar_dn_to_db(
        out_arrs['HH'], cf_db=cf_db, nodata=1.0
    )
    hv_db = sar_physics.calibrate_palsar_dn_to_db(
        out_arrs['HV'], cf_db=cf_db, nodata=1.0
    )
    mask_arr = out_arrs['mask']
    valid_land = (
        np.isfinite(mask_arr)
        & (mask_arr >= 250.0)
        & np.isfinite(hh_db)
        & np.isfinite(hv_db)
    )
    return str(item['id']), hh_db, hv_db, out_arrs['linci'], valid_land

  with futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    for tid, hh_db, hv_db, linci_arr, v_land in pool.map(
        _load_palsar_tile, selected_l
    ):
      fill = (~l_valid) & v_land
      if np.any(fill):
        hh_mosaic[fill] = hh_db[fill]
        hv_mosaic[fill] = hv_db[fill]
        linci_mosaic[fill] = linci_arr[fill]
        l_valid[fill] = True
        l_ids.append(tid)

  if not np.any(l_valid):
    return None

  c_vv_sum = np.zeros((h, w), dtype=np.float64)
  c_vh_sum = np.zeros((h, w), dtype=np.float64)
  c_cnt = np.zeros((h, w), dtype=np.int32)
  c_ids: list[str] = []
  try:
    s1_items = base.stac_search(
        session,
        base.MPC_SEARCH_URL,
        {
            'collections': ['sentinel-1-rtc'],
            'bbox': list(bbox.as_tuple()),
            'datetime': seasons.sar_cband_datetime,
            'limit': 30,
        },
    )
    chosen_s1: list[dict[str, Any]] = []
    for orbit in ('ascending', 'descending'):
      orb_items = [
          it
          for it in s1_items
          if str(it.get('properties', {}).get('sat:orbit_state', '')).lower()
          == orbit
      ]
      orb_items.sort(
          key=lambda it: (
              round(base.bbox_overlap_fraction(it.get('bbox', []), bbox), 2),
              str(it.get('properties', {}).get('datetime', '')),
          ),
          reverse=True,
      )
      seen_rel: set[tuple[Any, Any]] = set()
      for it in orb_items:
        props = it.get('properties', {})
        rk = (props.get('sat:relative_orbit'), props.get('s1:slice_number'))
        if rk in seen_rel:
          continue
        seen_rel.add(rk)
        chosen_s1.append(it)
        if len(seen_rel) >= 3:
          break

    def _load_s1_item(
        item: Mapping[str, Any],
    ) -> tuple[str, np.ndarray, np.ndarray]:
      vv_href, vv_epsg, vv_tf, _, _, vv_nd = base.parse_asset_meta(item, 'vv')
      vh_href, vh_epsg, vh_tf, _, _, vh_nd = base.parse_asset_meta(item, 'vh')
      vv_raw = cog.read_cog_window(
          signer.sign_href(vv_href, 'sentinel-1-rtc'),
          lon_grid,
          lat_grid,
          desired_pixel_size_m=max(pixel_size_m, 20.0),
          stac_epsg=vv_epsg,
          stac_transform=vv_tf,
          nodata=vv_nd,
          session=session,
      )
      vh_raw = cog.read_cog_window(
          signer.sign_href(vh_href, 'sentinel-1-rtc'),
          lon_grid,
          lat_grid,
          desired_pixel_size_m=max(pixel_size_m, 20.0),
          stac_epsg=vh_epsg,
          stac_transform=vh_tf,
          nodata=vh_nd,
          session=session,
      )
      return (
          str(item['id']),
          sar_physics.linear_gamma0_to_db(vv_raw, nodata=vv_nd or -32768.0),
          sar_physics.linear_gamma0_to_db(vh_raw, nodata=vh_nd or -32768.0),
      )

    if chosen_s1:
      with futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sid, vv_db, vh_db in pool.map(_load_s1_item, chosen_s1):
          ok = np.isfinite(vv_db) & np.isfinite(vh_db)
          if np.any(ok):
            c_vv_sum[ok] += vv_db[ok]
            c_vh_sum[ok] += vh_db[ok]
            c_cnt[ok] += 1
            c_ids.append(sid)
  except (requests.RequestException, ValueError, KeyError) as err:
    logger.warning('Sentinel-1 C-band RTC fetch skipped: %s', err)

  has_c = bool(np.any(c_cnt > 0))
  c_valid = c_cnt > 0
  c_vv = np.where(c_valid, c_vv_sum / np.maximum(c_cnt, 1), np.nan).astype(
      np.float32
  )
  c_vh = np.where(c_valid, c_vh_sum / np.maximum(c_cnt, 1), np.nan).astype(
      np.float32
  )
  nisar_cnt = query_nasa_nisar_granule_count(session, bbox)

  logger.info(
      'Loaded dual-frequency SAR: L-band valid=%.1f%% (%d PALSAR-2 tiles), '
      'C-band valid=%.1f%% (%d S1-RTC asc/desc scenes), NISAR CMR=%d',
      float(np.mean(l_valid)) * 100.0,
      len(l_ids),
      float(np.mean(c_valid)) * 100.0 if has_c else 0.0,
      len(c_ids),
      nisar_cnt,
  )
  return sar_physics.SarStack(
      lband_hh_db=hh_mosaic,
      lband_hv_db=hv_mosaic,
      lband_valid_mask=l_valid,
      lband_linci_deg=linci_mosaic,
      cband_vv_db=c_vv if has_c else None,
      cband_vh_db=c_vh if has_c else None,
      cband_valid_mask=c_valid if has_c else None,
      lband_scene_id='+'.join(sorted(l_ids)),
      cband_scene_id='+'.join(c_ids[:6]) if c_ids else 'none',
      nisar_granule_count=nisar_cnt,
  )
