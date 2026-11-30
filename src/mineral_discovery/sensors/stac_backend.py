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

"""Zero-credential open STAC + NASA CMR backend with local disk caching."""

import hashlib
import os

from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.geo.grid import GeoBBox
from mineral_discovery.physics import sar as sar_physics
from mineral_discovery.physics import spectral
from mineral_discovery.sensors import base
from mineral_discovery.sensors import optical_stac
from mineral_discovery.sensors import sar_stac
import numpy as np

_MAX_WORKERS = 6


class OpenStacBackend:
  """Zero-credential satellite ingestion backend over Element84, MPC, and CMR."""

  def __init__(
      self,
      cache_dir: str = '',
      seasons: SeasonSchedule = SeasonSchedule(),
      max_workers: int = _MAX_WORKERS,
  ) -> None:
    self._session = base.build_http_session()
    self._signer = base.MpcTokenSigner(self._session)
    self._seasons = seasons
    self._cache_dir = cache_dir
    if cache_dir:
      os.makedirs(cache_dir, exist_ok=True)
    self._max_workers = max_workers

  def _cache_path(self, key: str) -> str:
    digest = hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]
    return os.path.join(self._cache_dir, f'{digest}.npz')

  def fetch_dem(self, bbox: GeoBBox, pixel_size_m: float) -> np.ndarray:
    """Fetches and caches Copernicus DEM GLO-30 onto bbox at pixel_size_m."""
    cache_key = f'dem_{bbox.as_tuple()}_{pixel_size_m:.1f}'
    if self._cache_dir:
      cpath = self._cache_path(cache_key)
      if os.path.isfile(cpath):
        with np.load(cpath) as loaded:
          return loaded['dem'].astype(np.float32)

    mosaic = optical_stac.fetch_copernicus_dem(
        self._session, self._signer, bbox, pixel_size_m, self._max_workers
    )
    if self._cache_dir:
      np.savez_compressed(self._cache_path(cache_key), dem=mosaic)
    return mosaic

  def fetch_sentinel2_season(
      self,
      bbox: GeoBBox,
      pixel_size_m: float,
      season: str,
  ) -> spectral.Sentinel2Stack | None:
    """Fetches and caches a low-cloud dry-season Sentinel-2 L2A mosaic."""
    season_tag = f'{season}_{self._seasons.primary_windows}_{self._seasons.secondary_windows}'
    cache_key = f's2_{season_tag}_{bbox.as_tuple()}_{pixel_size_m:.1f}'
    if self._cache_dir:
      cpath = self._cache_path(cache_key)
      if os.path.isfile(cpath):
        with np.load(cpath, allow_pickle=False) as loaded:
          return spectral.Sentinel2Stack(
              blue=loaded['blue'],
              green=loaded['green'],
              red=loaded['red'],
              nir08=loaded['nir08'],
              swir16=loaded['swir16'],
              swir22=loaded['swir22'],
              scl=loaded['scl'],
              sun_azimuth_deg=float(loaded['sun_azimuth_deg']),
              sun_zenith_deg=float(loaded['sun_zenith_deg']),
              scene_id=str(loaded['scene_id']),
              acquisition_date=str(loaded['acquisition_date']),
          )

    stack = optical_stac.fetch_sentinel2_season(
        self._session,
        bbox,
        pixel_size_m,
        season,
        seasons=self._seasons,
        max_workers=self._max_workers,
    )
    if stack is not None and self._cache_dir:
      np.savez_compressed(
          self._cache_path(cache_key),
          blue=stack.blue,
          green=stack.green,
          red=stack.red,
          nir08=stack.nir08,
          swir16=stack.swir16,
          swir22=stack.swir22,
          scl=stack.scl,
          sun_azimuth_deg=np.array(stack.sun_azimuth_deg),
          sun_zenith_deg=np.array(stack.sun_zenith_deg),
          scene_id=np.array(stack.scene_id),
          acquisition_date=np.array(stack.acquisition_date),
      )
    return stack

  def fetch_aster_swir_tir(
      self,
      bbox: GeoBBox,
      pixel_size_m: float,
      max_scenes: int = 3,
  ) -> spectral.AsterStack | None:
    """Fetches and caches pre-2008 ASTER L1T 6-band SWIR + 5-band TIR."""
    cache_key = f'aster_{bbox.as_tuple()}_{pixel_size_m:.1f}'
    if self._cache_dir:
      cpath = self._cache_path(cache_key)
      if os.path.isfile(cpath):
        with np.load(cpath, allow_pickle=False) as loaded:
          swir = loaded['swir'] if bool(loaded['has_swir']) else None
          tir = loaded['tir'] if bool(loaded['has_tir']) else None
          return spectral.AsterStack(
              swir_reflectance=swir,
              tir_radiance=tir,
              scene_id=str(loaded['scene_id']),
              acquisition_date=str(loaded['acquisition_date']),
          )

    stack = optical_stac.fetch_aster_swir_tir(
        self._session,
        self._signer,
        bbox,
        pixel_size_m,
        seasons=self._seasons,
        max_scenes=max_scenes,
    )
    if stack is not None and self._cache_dir:
      has_swir = stack.swir_reflectance is not None
      has_tir = stack.tir_radiance is not None
      np.savez_compressed(
          self._cache_path(cache_key),
          swir=stack.swir_reflectance if has_swir else np.array([]),
          tir=stack.tir_radiance if has_tir else np.array([]),
          has_swir=np.array(has_swir),
          has_tir=np.array(has_tir),
          scene_id=np.array(stack.scene_id),
          acquisition_date=np.array(stack.acquisition_date),
      )
    return stack

  def query_nasa_emit_granules(
      self, lon: float, lat: float, radius_deg: float = 0.05, limit: int = 5
  ) -> tuple[base.EmitGranuleRef, ...]:
    """Queries NASA CMR for open EMIT L2A 285-band granules covering (lon, lat)."""
    return sar_stac.query_nasa_emit_granules(
        self._session, lon, lat, radius_deg=radius_deg, limit=limit
    )

  def fetch_dual_frequency_sar(
      self, bbox: GeoBBox, pixel_size_m: float
  ) -> sar_physics.SarStack | None:
    """Fetches and caches co-registered L-band ALOS-2 + C-band Sentinel-1 RTC."""
    cache_key = (
        f'sar_lc_v1_{self._seasons.sar_cband_datetime}_'
        f'{bbox.as_tuple()}_{pixel_size_m:.1f}'
    )
    if self._cache_dir:
      cpath = self._cache_path(cache_key)
      if os.path.isfile(cpath):
        with np.load(cpath) as loaded:
          has_c = bool(loaded['has_cband'])
          return sar_physics.SarStack(
              lband_hh_db=loaded['lband_hh_db'].astype(np.float32),
              lband_hv_db=loaded['lband_hv_db'].astype(np.float32),
              lband_valid_mask=loaded['lband_valid_mask'].astype(bool),
              lband_linci_deg=loaded['lband_linci_deg'].astype(np.float32),
              cband_vv_db=(
                  loaded['cband_vv_db'].astype(np.float32) if has_c else None
              ),
              cband_vh_db=(
                  loaded['cband_vh_db'].astype(np.float32) if has_c else None
              ),
              cband_valid_mask=(
                  loaded['cband_valid_mask'].astype(bool) if has_c else None
              ),
              lband_scene_id=str(loaded['lband_scene_id']),
              cband_scene_id=str(loaded['cband_scene_id']),
              nisar_granule_count=int(loaded['nisar_granule_count']),
          )

    stack = sar_stac.fetch_dual_frequency_sar(
        self._session,
        self._signer,
        bbox,
        pixel_size_m,
        seasons=self._seasons,
        max_workers=self._max_workers,
    )
    if stack is not None and self._cache_dir:
      has_c = stack.cband_vv_db is not None
      empty = np.array([], dtype=np.float32)
      np.savez_compressed(
          self._cache_path(cache_key),
          lband_hh_db=stack.lband_hh_db,
          lband_hv_db=stack.lband_hv_db,
          lband_valid_mask=stack.lband_valid_mask.astype(np.uint8),
          lband_linci_deg=(
              stack.lband_linci_deg
              if stack.lband_linci_deg is not None
              else empty
          ),
          has_cband=np.array(has_c),
          cband_vv_db=stack.cband_vv_db if has_c else empty,
          cband_vh_db=stack.cband_vh_db if has_c else empty,
          cband_valid_mask=(
              stack.cband_valid_mask.astype(np.uint8)
              if stack.cband_valid_mask is not None
              else np.array([], dtype=np.uint8)
          ),
          lband_scene_id=np.array(stack.lband_scene_id),
          cband_scene_id=np.array(stack.cband_scene_id),
          nisar_granule_count=np.array(stack.nisar_granule_count),
      )
    return stack
