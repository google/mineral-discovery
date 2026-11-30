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

"""Open STAC fetchers for Copernicus DEM, Sentinel-2 L2A, and ASTER L1T."""

from collections.abc import Mapping, Sequence
from concurrent import futures
import logging
from typing import Any

from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.geo import cog
from mineral_discovery.geo import grid
from mineral_discovery.physics import spectral
from mineral_discovery.sensors import base
import numpy as np
import requests

logger = logging.getLogger(__name__)

_S2_BAND_KEYS = ('blue', 'green', 'red', 'nir08', 'swir16', 'swir22', 'scl')


def fetch_copernicus_dem(
    session: requests.Session,
    signer: base.MpcTokenSigner,
    bbox: grid.GeoBBox,
    pixel_size_m: float,
    max_workers: int = 6,
) -> np.ndarray:
  """Fetches and mosaics Copernicus DEM GLO-30 onto bbox at pixel_size_m."""
  lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(bbox, pixel_size_m)
  items = base.stac_search(
      session,
      base.MPC_SEARCH_URL,
      {
          'collections': ['cop-dem-glo-30'],
          'bbox': list(bbox.as_tuple()),
          'limit': 12,
      },
  )
  mosaic = np.full(lon_grid.shape, np.nan, dtype=np.float32)

  def _load_tile(item: Mapping[str, Any]) -> np.ndarray:
    href, epsg, transform, scale, offset, nodata = base.parse_asset_meta(
        item, 'data'
    )
    signed = signer.sign_href(href, 'cop-dem-glo-30')
    return cog.read_cog_window(
        signed,
        lon_grid,
        lat_grid,
        desired_pixel_size_m=pixel_size_m,
        stac_epsg=epsg,
        stac_transform=transform,
        nodata=nodata,
        scale=scale,
        offset=offset,
        nearest=False,
        session=session,
    )

  with futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    for tile_arr in pool.map(_load_tile, items):
      fill = np.isnan(mosaic) & np.isfinite(tile_arr)
      mosaic[fill] = tile_arr[fill]
  return mosaic


def _select_best_s2_mosaic_items(
    session: requests.Session,
    bbox: grid.GeoBBox,
    date_windows: Sequence[str],
    max_cloud_cover: float = 20.0,
) -> list[dict[str, Any]]:
  """Selects lowest-cloud, lowest-snow Sentinel-2 items per MGRS tile."""
  all_items: list[dict[str, Any]] = []
  for dt_range in date_windows:
    found = base.stac_search(
        session,
        base.ELEMENT84_SEARCH_URL,
        {
            'collections': ['sentinel-2-l2a'],
            'bbox': list(bbox.as_tuple()),
            'datetime': dt_range,
            'query': {'eo:cloud_cover': {'lt': max_cloud_cover}},
            'limit': 40,
        },
    )
    all_items.extend(found)
    if len(all_items) >= 20:
      break

  best_by_tile: dict[str, dict[str, Any]] = {}
  for item in all_items:
    props = item.get('properties', {})
    tile_code = str(
        props.get('grid:code')
        or f"{props.get('mgrs:utm_zone', '')}{props.get('mgrs:latitude_band', '')}{props.get('mgrs:grid_square', '')}"
        or item['id']
    )
    cloud = float(props.get('eo:cloud_cover', 100.0))
    snow = float(props.get('s2:snow_ice_percentage', 50.0))
    rank_score = cloud + 0.8 * snow
    prev = best_by_tile.get(tile_code)
    if prev is None or rank_score < prev['_rank_score']:
      item_copy = dict(item)
      item_copy['_rank_score'] = rank_score
      item_copy['_overlap'] = base.bbox_overlap_fraction(
          item.get('bbox', []), bbox
      )
      best_by_tile[tile_code] = item_copy

  ranked = sorted(
      best_by_tile.values(),
      key=lambda x: (-x['_overlap'], x['_rank_score']),
  )
  return ranked[:6]


def fetch_sentinel2_season(
    session: requests.Session,
    bbox: grid.GeoBBox,
    pixel_size_m: float,
    season: str,
    seasons: SeasonSchedule = SeasonSchedule(),
    max_workers: int = 6,
) -> spectral.Sentinel2Stack | None:
  """Fetches a low-cloud dry-season Sentinel-2 L2A mosaic over bbox."""
  if season in ('primary', 'post_monsoon'):
    windows = seasons.primary_windows
  elif season in ('secondary', 'pre_monsoon'):
    windows = seasons.secondary_windows
  else:
    raise ValueError(f'Unknown season key: {season!r}')

  items = _select_best_s2_mosaic_items(session, bbox, windows)
  if not items:
    logger.warning('No Sentinel-2 scenes found for %s over %s', season, bbox)
    return None

  lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(bbox, pixel_size_m)
  mosaic_bands: dict[str, np.ndarray] = {
      key: np.full(
          lon_grid.shape,
          0 if key == 'scl' else np.nan,
          dtype=np.uint8 if key == 'scl' else np.float32,
      )
      for key in _S2_BAND_KEYS
  }

  def _read_single_band(
      args: tuple[Mapping[str, Any], str],
  ) -> tuple[str, np.ndarray]:
    item, band_key = args
    href, epsg, transform, scale, offset, nodata = base.parse_asset_meta(
        item, band_key
    )
    is_scl = band_key == 'scl'
    arr = cog.read_cog_window(
        href,
        lon_grid,
        lat_grid,
        desired_pixel_size_m=pixel_size_m,
        stac_epsg=epsg,
        stac_transform=transform,
        nodata=nodata,
        scale=1.0 if is_scl else scale,
        offset=0.0 if is_scl else offset,
        nearest=is_scl,
        session=session,
    )
    if is_scl:
      arr = np.where(np.isfinite(arr), arr, 0).astype(np.uint8)
    else:
      arr = np.where(np.isfinite(arr) & (arr > 0.005), arr, np.nan).astype(
          np.float32
      )
    return band_key, arr

  for item in items:
    tasks = [(item, key) for key in _S2_BAND_KEYS if key in item['assets']]
    tile_data: dict[str, np.ndarray] = {}
    with futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
      for band_key, arr in pool.map(_read_single_band, tasks):
        tile_data[band_key] = arr
    if 'scl' not in tile_data or 'red' not in tile_data:
      continue
    tile_bare = (tile_data['scl'] == 5) | (tile_data['scl'] == 7)
    cur_bare = (mosaic_bands['scl'] == 5) | (mosaic_bands['scl'] == 7)
    cur_empty = np.isnan(mosaic_bands['red'])
    tile_valid = np.isfinite(tile_data['red'])
    take = tile_valid & (cur_empty | (tile_bare & ~cur_bare))
    for key, arr in tile_data.items():
      mosaic_bands[key][take] = arr[take]

  props0 = items[0].get('properties', {})
  sun_az = float(props0.get('view:sun_azimuth', 155.0))
  sun_el = float(props0.get('view:sun_elevation', 52.0))
  sun_zenith = max(5.0, min(80.0, 90.0 - sun_el))
  scene_ids = '+'.join(str(it['id']) for it in items)
  acq_date = str(props0.get('datetime', ''))[:10]

  return spectral.Sentinel2Stack(
      blue=mosaic_bands['blue'],
      green=mosaic_bands['green'],
      red=mosaic_bands['red'],
      nir08=mosaic_bands['nir08'],
      swir16=mosaic_bands['swir16'],
      swir22=mosaic_bands['swir22'],
      scl=mosaic_bands['scl'],
      sun_azimuth_deg=sun_az,
      sun_zenith_deg=sun_zenith,
      scene_id=scene_ids,
      acquisition_date=acq_date,
  )


def fetch_aster_swir_tir(
    session: requests.Session,
    signer: base.MpcTokenSigner,
    bbox: grid.GeoBBox,
    pixel_size_m: float,
    seasons: SeasonSchedule = SeasonSchedule(),
    max_scenes: int = 3,
) -> spectral.AsterStack | None:
  """Fetches and calibrates pre-2008 ASTER L1T 6-band SWIR + 5-band TIR."""
  items = base.stac_search(
      session,
      base.MPC_SEARCH_URL,
      {
          'collections': ['aster-l1t'],
          'bbox': list(bbox.as_tuple()),
          'datetime': '2000-03-01T00:00:00Z/2008-03-31T23:59:59Z',
          'query': {'eo:cloud_cover': {'lt': 20}},
          'limit': 20,
      },
  )
  valid_items = [
      it
      for it in items
      if 'SWIR' in it.get('assets', {}) and 'TIR' in it.get('assets', {})
  ]
  if not valid_items:
    return None

  def _aster_priority(item: Mapping[str, Any]) -> tuple[float, float]:
    dt = str(item.get('properties', {}).get('datetime', ''))
    month = int(dt[5:7]) if len(dt) >= 7 and dt[5:7].isdigit() else 1
    if month in seasons.aster_preferred_months:
      season_penalty = 0.0
    elif month in seasons.aster_shoulder_months:
      season_penalty = 10.0
    else:
      season_penalty = 25.0
    cloud = float(item.get('properties', {}).get('eo:cloud_cover', 50.0))
    overlap = base.bbox_overlap_fraction(item.get('bbox', []), bbox)
    return (-round(overlap, 2), cloud + season_penalty)

  valid_items.sort(key=_aster_priority)
  selected = valid_items[:max_scenes]

  lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(bbox, pixel_size_m)
  swir_mosaic = np.full((6, *lon_grid.shape), np.nan, dtype=np.float32)
  tir_mosaic = np.full((5, *lon_grid.shape), np.nan, dtype=np.float32)
  used_ids: list[str] = []

  for item in selected:
    try:
      swir_href, epsg_s, tf_s, _, _, _ = base.parse_asset_meta(item, 'SWIR')
      tir_href, epsg_t, tf_t, _, _, _ = base.parse_asset_meta(item, 'TIR')
      raw_swir = cog.read_cog_window(
          signer.sign_href(swir_href, 'aster-l1t'),
          lon_grid,
          lat_grid,
          desired_pixel_size_m=max(pixel_size_m, 30.0),
          stac_epsg=epsg_s,
          stac_transform=tf_s,
          nodata=0.0,
          session=session,
      )
      raw_tir = cog.read_cog_window(
          signer.sign_href(tir_href, 'aster-l1t'),
          lon_grid,
          lat_grid,
          desired_pixel_size_m=max(pixel_size_m, 90.0),
          stac_epsg=epsg_t,
          stac_transform=tf_t,
          nodata=0.0,
          session=session,
      )
      cal_swir = spectral.calibrate_aster_swir(raw_swir)
      cal_tir = spectral.calibrate_aster_tir(raw_tir)

      fill_s = np.isnan(swir_mosaic[0]) & np.isfinite(cal_swir[0])
      if np.any(fill_s):
        for b_idx in range(6):
          swir_mosaic[b_idx, fill_s] = cal_swir[b_idx, fill_s]
      fill_t = np.isnan(tir_mosaic[0]) & np.isfinite(cal_tir[0])
      if np.any(fill_t):
        for b_idx in range(5):
          tir_mosaic[b_idx, fill_t] = cal_tir[b_idx, fill_t]
      used_ids.append(str(item['id']))
    except (requests.RequestException, ValueError, KeyError) as err:
      logger.warning('Skipping ASTER scene %s: %s', item.get('id'), err)

  has_swir = bool(np.any(np.isfinite(swir_mosaic[0])))
  has_tir = bool(np.any(np.isfinite(tir_mosaic[0])))
  if not has_swir and not has_tir:
    return None

  acq = str(selected[0].get('properties', {}).get('datetime', ''))[:10]
  return spectral.AsterStack(
      swir_reflectance=swir_mosaic if has_swir else None,
      tir_radiance=tir_mosaic if has_tir else None,
      scene_id='+'.join(used_ids),
      acquisition_date=acq,
  )
