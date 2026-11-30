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

"""Shared STAC HTTP helpers, Planetary Computer token signer, and protocols."""

from collections.abc import Mapping, Sequence
import dataclasses
import threading
import time
from typing import Any, Protocol

from mineral_discovery.geo.grid import GeoBBox
from mineral_discovery.physics.spectral import AsterStack
from mineral_discovery.physics.spectral import Sentinel2Stack
import numpy as np
import requests

ELEMENT84_SEARCH_URL = 'https://earth-search.aws.element84.com/v1/search'
MPC_SEARCH_URL = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
MPC_SAS_URL_TMPL = (
    'https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}'
)
NASA_CMR_GRANULES_URL = 'https://cmr.earthdata.nasa.gov/search/granules.json'
USER_AGENT = 'mineral-discovery/0.1'


@dataclasses.dataclass(frozen=True)
class EmitGranuleRef:
  """Metadata reference to an open NASA EMIT L2A 285-band hyperspectral scene."""

  granule_id: str
  time_start: str
  reflectance_url: str
  browse_url: str


class SatelliteBackend(Protocol):
  """Protocol implemented by OpenStacBackend and deterministic test fakes."""

  def fetch_dem(self, bbox: GeoBBox, pixel_size_m: float) -> np.ndarray:
    ...

  def fetch_sentinel2_season(
      self,
      bbox: GeoBBox,
      pixel_size_m: float,
      season: str,
  ) -> Sentinel2Stack | None:
    ...

  def fetch_aster_swir_tir(
      self,
      bbox: GeoBBox,
      pixel_size_m: float,
      max_scenes: int = 3,
  ) -> AsterStack | None:
    ...

  def query_nasa_emit_granules(
      self, lon: float, lat: float, radius_deg: float = 0.05, limit: int = 5
  ) -> tuple[EmitGranuleRef, ...]:
    ...


def build_http_session(user_agent: str = USER_AGENT) -> requests.Session:
  """Creates a pooled requests.Session for concurrent COG and STAC requests."""
  session = requests.Session()
  adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
  session.mount('https://', adapter)
  session.mount('http://', adapter)
  session.headers.update({'User-Agent': user_agent})
  return session


class MpcTokenSigner:
  """Thread-safe cache for anonymous Microsoft Planetary Computer SAS tokens."""

  def __init__(self, session: requests.Session) -> None:
    self._session = session
    self._cache: dict[str, tuple[str, float]] = {}
    self._lock = threading.Lock()

  def get_token(self, collection: str) -> str:
    now = time.time()
    with self._lock:
      cached = self._cache.get(collection)
      if cached is not None and cached[1] > now + 60.0:
        return cached[0]
    url = MPC_SAS_URL_TMPL.format(collection=collection)
    resp = self._session.get(url, timeout=20.0)
    resp.raise_for_status()
    token = str(resp.json()['token'])
    with self._lock:
      self._cache[collection] = (token, now + 1800.0)
    return token

  def sign_href(self, href: str, collection: str) -> str:
    token = self.get_token(collection)
    sep = '&' if '?' in href else '?'
    return f'{href}{sep}{token}'


def stac_search(
    session: requests.Session,
    endpoint: str,
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Executes a STAC POST search with exponential retry backoff."""
  last_err: Exception | None = None
  for attempt in range(4):
    try:
      resp = session.post(endpoint, json=payload, timeout=30.0)
      resp.raise_for_status()
      return list(resp.json().get('features', []))
    except requests.RequestException as err:
      last_err = err
      if attempt < 3:
        time.sleep(0.4 * (2**attempt))
  assert last_err is not None
  raise last_err


def parse_asset_meta(
    item: Mapping[str, Any], asset_key: str
) -> tuple[str, int | None, Sequence[float] | None, float, float, float | None]:
  """Extracts href, EPSG, transform, scale, offset, and nodata from STAC."""
  asset = item['assets'][asset_key]
  href = str(asset['href'])
  props = item.get('properties', {})
  epsg = asset.get('proj:epsg', props.get('proj:epsg'))
  transform = asset.get('proj:transform')
  scale = 1.0
  offset = 0.0
  nodata: float | None = 0.0
  raster_bands = asset.get('raster:bands')
  if raster_bands and isinstance(raster_bands, list):
    b0 = raster_bands[0]
    scale = float(b0.get('scale', 1.0))
    offset = float(b0.get('offset', 0.0))
    if 'nodata' in b0:
      nodata = None if b0['nodata'] is None else float(b0['nodata'])
  return (
      href,
      (int(epsg) if epsg is not None else None),
      transform,
      scale,
      offset,
      nodata,
  )


def bbox_overlap_fraction(item_bbox: Sequence[float], target: GeoBBox) -> float:
  """Returns fraction of target bbox area covered by item_bbox."""
  if len(item_bbox) < 4:
    return 0.0
  x0 = max(float(item_bbox[0]), target.lon_min)
  y0 = max(float(item_bbox[1]), target.lat_min)
  x1 = min(float(item_bbox[2]), target.lon_max)
  y1 = min(float(item_bbox[3]), target.lat_max)
  if x1 <= x0 or y1 <= y0:
    return 0.0
  target_area = max(
      (target.lon_max - target.lon_min) * (target.lat_max - target.lat_min),
      1e-12,
  )
  return ((x1 - x0) * (y1 - y0)) / target_area
