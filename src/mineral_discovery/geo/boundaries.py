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

"""Region-agnostic vector border & protected-area polygon masking.

Loads open-license vector boundaries configured by any RegionConfig:
  - Optional country ADM0 border from GeoBoundaries (CC BY 4.0) for any ISO3
  - Optional Conservation Areas, National Parks, and Reserves from
    OpenStreetMap Nominatim (ODbL)

Performs exact horizontal scanline ray-casting in pure NumPy.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import logging
import math
import os
import time
from typing import Any, TYPE_CHECKING
import urllib.parse

import numpy as np
import requests

if TYPE_CHECKING:
  from mineral_discovery.config.schema import RegionConfig

logger = logging.getLogger(__name__)

_GEOBOUNDARIES_ADM0_API_TMPL = (
    'https://www.geoboundaries.org/api/current/gbOpen/{iso3}/ADM0/'
)
_NOMINATIM_SEARCH_URL = 'https://nominatim.openstreetmap.org/search'
_USER_AGENT = 'mineral-discovery-boundaries/0.1'
_HTTP_TIMEOUT_S = 30.0


@dataclasses.dataclass(frozen=True)
class PolygonShape:
  """Named polygon or multipolygon composed of closed (lon, lat) rings."""

  name: str
  category: str
  rings: tuple[np.ndarray, ...]
  bbox: tuple[float, float, float, float]


@dataclasses.dataclass(frozen=True)
class BoundaryClassification:
  """Exact point-in-polygon region border and protected-area status."""

  inside_region: bool
  is_conservation_area: bool
  conservation_status: str
  protected_areas: tuple[str, ...]
  nearest_protected_area_name: str = ''
  nearest_protected_area_km: float = 999.0


def extract_rings_from_geojson_geometry(
    geometry: dict[str, Any],
) -> tuple[np.ndarray, ...]:
  """Extracts all closed (N, 2) float64 rings from GeoJSON Polygon/MultiPolygon."""
  gtype = geometry.get('type', '')
  coords = geometry.get('coordinates', [])
  rings: list[np.ndarray] = []

  def _add_ring(raw_ring: Sequence[Sequence[float]]) -> None:
    arr = np.asarray(raw_ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
      return
    arr = arr[:, :2]
    if not np.allclose(arr[0], arr[-1]):
      arr = np.vstack([arr, arr[0:1]])
    rings.append(arr)

  if gtype == 'Polygon':
    for ring in coords:
      _add_ring(ring)
  elif gtype == 'MultiPolygon':
    for poly in coords:
      for ring in poly:
        _add_ring(ring)
  return tuple(rings)


def build_polygon_shape(
    name: str,
    category: str,
    rings: Sequence[np.ndarray],
) -> PolygonShape:
  """Constructs a PolygonShape with precomputed bounding envelope."""
  clean_rings: list[np.ndarray] = []
  lon_min, lat_min = float('inf'), float('inf')
  lon_max, lat_max = float('-inf'), float('-inf')
  for ring in rings:
    arr = np.asarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
      continue
    arr = arr[:, :2]
    if not np.allclose(arr[0], arr[-1]):
      arr = np.vstack([arr, arr[0:1]])
    clean_rings.append(arr)
    lon_min = min(lon_min, float(np.min(arr[:, 0])))
    lon_max = max(lon_max, float(np.max(arr[:, 0])))
    lat_min = min(lat_min, float(np.min(arr[:, 1])))
    lat_max = max(lat_max, float(np.max(arr[:, 1])))
  if not clean_rings:
    raise ValueError(f'PolygonShape {name!r} has no valid rings.')
  return PolygonShape(
      name=name,
      category=category,
      rings=tuple(clean_rings),
      bbox=(lon_min, lat_min, lon_max, lat_max),
  )


def _concat_edges(
    shape: PolygonShape,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  x0s, y0s, x1s, y1s = [], [], [], []
  for ring in shape.rings:
    x0s.append(ring[:-1, 0])
    y0s.append(ring[:-1, 1])
    x1s.append(ring[1:, 0])
    y1s.append(ring[1:, 1])
  return (
      np.concatenate(x0s),
      np.concatenate(y0s),
      np.concatenate(x1s),
      np.concatenate(y1s),
  )


def point_in_shape(shape: PolygonShape, lon: float, lat: float) -> bool:
  """Exact horizontal ray-casting point-in-polygon check for one (lon, lat)."""
  lon_min, lat_min, lon_max, lat_max = shape.bbox
  if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
    return False
  x0, y0, x1, y1 = _concat_edges(shape)
  crosses_y = (y0 > lat) != (y1 > lat)
  if not np.any(crosses_y):
    return False
  cx0, cy0, cx1, cy1 = (
      x0[crosses_y],
      y0[crosses_y],
      x1[crosses_y],
      y1[crosses_y],
  )
  x_cross = cx0 + (lat - cy0) * (cx1 - cx0) / (cy1 - cy0)
  return bool(int(np.sum(lon < x_cross)) % 2 == 1)


def grid_in_shape(
    shape: PolygonShape,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
) -> np.ndarray:
  """Fast exact scanline rasterization of a PolygonShape onto a 2D WGS84 grid."""
  h, w = lon_grid.shape
  mask = np.zeros((h, w), dtype=bool)
  lon_min, lat_min, lon_max, lat_max = shape.bbox

  g_lon_min = float(np.min(lon_grid))
  g_lon_max = float(np.max(lon_grid))
  g_lat_min = float(np.min(lat_grid))
  g_lat_max = float(np.max(lat_grid))
  if (
      g_lon_max < lon_min
      or g_lon_min > lon_max
      or g_lat_max < lat_min
      or g_lat_min > lat_max
  ):
    return mask

  x0, y0, x1, y1 = _concat_edges(shape)
  edge_keep = (
      (np.maximum(y0, y1) >= g_lat_min)
      & (np.minimum(y0, y1) <= g_lat_max)
      & (np.maximum(x0, x1) >= g_lon_min)
  )
  if not np.any(edge_keep):
    return mask
  x0, y0, x1, y1 = x0[edge_keep], y0[edge_keep], x1[edge_keep], y1[edge_keep]

  lons_1d = lon_grid[0, :]
  lats_1d = lat_grid[:, 0]
  for row_idx in range(h):
    y = float(lats_1d[row_idx])
    if y < lat_min or y > lat_max:
      continue
    crosses = (y0 > y) != (y1 > y)
    if not np.any(crosses):
      continue
    cx0, cy0, cx1, cy1 = x0[crosses], y0[crosses], x1[crosses], y1[crosses]
    x_cross = cx0 + (y - cy0) * (cx1 - cx0) / (cy1 - cy0)
    counts = np.sum(lons_1d[:, None] < x_cross[None, :], axis=1)
    mask[row_idx, :] = (counts % 2) == 1
  return mask


class RegionBoundaryIndex:
  """Generic region border and protected-area spatial classifier."""

  def __init__(
      self,
      region_border: PolygonShape | None,
      protected_areas: Sequence[PolygonShape],
  ) -> None:
    self._region_border = region_border
    self._protected_areas = tuple(protected_areas)

  @property
  def region_border(self) -> PolygonShape | None:
    return self._region_border

  @property
  def protected_areas(self) -> tuple[PolygonShape, ...]:
    return self._protected_areas

  def is_inside_region(self, lon: float, lat: float) -> bool:
    if self._region_border is None:
      return True
    return point_in_shape(self._region_border, lon, lat)

  def region_mask(
      self, lon_grid: np.ndarray, lat_grid: np.ndarray
  ) -> np.ndarray:
    if self._region_border is None:
      return np.ones(lon_grid.shape, dtype=bool)
    return grid_in_shape(self._region_border, lon_grid, lat_grid)

  def _nearest_pa_edge(self, lon: float, lat: float) -> tuple[str, float]:
    best_name = ''
    best_km = 999.0
    cos_lat = math.cos(math.radians(lat))
    for pa in self._protected_areas:
      for ring in pa.rings:
        dlat = (ring[:, 1] - lat) * 111.132
        dlon = (ring[:, 0] - lon) * 111.320 * cos_lat
        dmin = float(np.min(np.hypot(dlat, dlon)))
        if dmin < best_km:
          best_km = dmin
          best_name = pa.name
    return best_name, round(best_km, 2)

  def classify_point(self, lon: float, lat: float) -> BoundaryClassification:
    """Classifies whether (lon, lat) is inside region border / protected areas."""
    inside = self.is_inside_region(lon, lat)
    hits = [pa for pa in self._protected_areas if point_in_shape(pa, lon, lat)]
    if not hits:
      near_name, near_km = self._nearest_pa_edge(lon, lat)
      return BoundaryClassification(
          inside_region=inside,
          is_conservation_area=False,
          conservation_status='NON_CONSERVATION',
          protected_areas=(),
          nearest_protected_area_name=near_name,
          nearest_protected_area_km=near_km,
      )
    cats = {h.category for h in hits}
    if 'NATIONAL_PARK' in cats:
      status = 'NATIONAL_PARK'
    elif 'CONSERVATION_AREA' in cats:
      status = 'CONSERVATION_AREA'
    else:
      status = hits[0].category
    return BoundaryClassification(
        inside_region=inside,
        is_conservation_area=True,
        conservation_status=status,
        protected_areas=tuple(h.name for h in hits),
        nearest_protected_area_name=hits[0].name,
        nearest_protected_area_km=0.0,
    )

  def export_simplified_geojson(
      self, output_path: str, max_vertices_per_ring: int = 800
  ) -> None:
    """Exports simplified region border + protected areas GeoJSON for web UI."""
    features: list[dict[str, Any]] = []

    def _simplify_ring(ring: np.ndarray) -> list[list[float]]:
      n = ring.shape[0]
      if n <= max_vertices_per_ring:
        pts = ring
      else:
        step = max(1, n // max_vertices_per_ring)
        pts = np.vstack([ring[::step], ring[-1:]])
      return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts]

    all_shapes: list[PolygonShape] = []
    if self._region_border is not None:
      all_shapes.append(self._region_border)
    all_shapes.extend(self._protected_areas)

    for shp in all_shapes:
      polys = [[_simplify_ring(r)] for r in shp.rings]
      features.append({
          'type': 'Feature',
          'properties': {'name': shp.name, 'category': shp.category},
          'geometry': {'type': 'MultiPolygon', 'coordinates': polys},
      })
    with open(output_path, 'w', encoding='utf-8') as f:
      json.dump(
          {'type': 'FeatureCollection', 'features': features},
          f,
          allow_nan=False,
      )


def load_or_fetch_boundaries(
    region_config: RegionConfig,
    cache_dir: str,
) -> RegionBoundaryIndex:
  """Loads cached or fetches open GeoBoundaries + OSM polygons for region_config."""
  os.makedirs(cache_dir, exist_ok=True)
  session = requests.Session()
  session.headers.update({'User-Agent': _USER_AGENT})

  border_shape: PolygonShape | None = None
  if region_config.country_iso3:
    iso3 = region_config.country_iso3.upper()
    border_path = os.path.join(
        cache_dir, f'{iso3.lower()}_adm0_geoboundaries.geojson'
    )
    if not os.path.isfile(border_path):
      logger.info(
          'Fetching official GeoBoundaries %s ADM0 border (CC BY 4.0)...', iso3
      )
      api_url = _GEOBOUNDARIES_ADM0_API_TMPL.format(iso3=iso3)
      meta_resp = session.get(api_url, timeout=_HTTP_TIMEOUT_S)
      meta_resp.raise_for_status()
      meta = meta_resp.json()
      dl_url = meta.get('gjDownloadURL') or meta.get(
          'simplifiedGeometryGeoJSON'
      )
      gj_resp = session.get(dl_url, timeout=60.0)
      gj_resp.raise_for_status()
      with open(border_path, 'wb') as f:
        f.write(gj_resp.content)

    with open(border_path, encoding='utf-8') as f:
      border_gj = json.load(f)
    border_rings: list[np.ndarray] = []
    for feat in border_gj.get('features', []):
      border_rings.extend(
          extract_rings_from_geojson_geometry(feat.get('geometry', {}))
      )
    border_shape = build_polygon_shape(
        region_config.country_name, 'COUNTRY_BORDER', border_rings
    )

  pa_shapes: list[PolygonShape] = []
  if region_config.protected_area_queries:
    pa_path = os.path.join(
        cache_dir, f'{region_config.region_id}_protected_areas_osm.geojson'
    )
    pa_features: list[dict[str, Any]] = []
    if os.path.isfile(pa_path):
      with open(pa_path, encoding='utf-8') as f:
        pa_features = list(json.load(f).get('features', []))
    existing_names = {
        str(ft.get('properties', {}).get('name', '')) for ft in pa_features
    }
    missing = [
        spec
        for spec in region_config.protected_area_queries
        if spec.name not in existing_names
    ]
    if missing:
      logger.info(
          'Fetching %d OpenStreetMap protected-area polygons (ODbL)...',
          len(missing),
      )
      for spec in missing:
        try:
          url = (
              f'{_NOMINATIM_SEARCH_URL}?q={urllib.parse.quote(spec.osm_query)}'
              '&format=jsonv2&polygon_geojson=1&limit=3'
          )
          resp = session.get(url, timeout=_HTTP_TIMEOUT_S)
          resp.raise_for_status()
          items = resp.json()
          chosen = next(
              (
                  it
                  for it in items
                  if it.get('geojson', {}).get('type')
                  in ('Polygon', 'MultiPolygon')
              ),
              None,
          )
          if chosen is not None:
            pa_features.append({
                'type': 'Feature',
                'properties': {'name': spec.name, 'category': spec.category},
                'geometry': chosen['geojson'],
            })
            logger.info(
                '  Fetched protected area: %s (%s)', spec.name, spec.category
            )
          else:
            logger.warning(
                '  No polygon returned by Nominatim for %s', spec.name
            )
        except requests.RequestException as err:
          logger.warning(
              '  Protected area fetch failed for %s: %s', spec.name, err
          )
        time.sleep(1.05)
      with open(pa_path, 'w', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': pa_features}, f)

    for feat in pa_features:
      props = feat.get('properties', {})
      rings = extract_rings_from_geojson_geometry(feat.get('geometry', {}))
      if rings:
        pa_shapes.append(
            build_polygon_shape(
                name=str(props.get('name', 'Protected Area')),
                category=str(props.get('category', 'CONSERVATION_AREA')),
                rings=rings,
            )
        )

  logger.info(
      'Loaded RegionBoundaryIndex for %s: border=%s, protected_areas=%d.',
      region_config.region_id,
      border_shape.name if border_shape is not None else 'none',
      len(pa_shapes),
  )
  return RegionBoundaryIndex(
      region_border=border_shape, protected_areas=pa_shapes
  )


def refresh_report_boundaries(
    output_dir: str,
    boundary_index: RegionBoundaryIndex,
) -> dict[str, int]:
  """Refreshes ONLY border/conservation metadata on a frozen scan directory."""
  boundary_index.export_simplified_geojson(
      os.path.join(output_dir, 'boundaries.geojson')
  )
  report_path = os.path.join(output_dir, 'discovery_report.json')
  with open(report_path, encoding='utf-8') as f:
    report = json.load(f)

  surviving_total = 0
  surviving_in_pa = 0
  changed_count = 0
  for target in report.get('targets', []):
    lon = float(target['lon'])
    lat = float(target['lat'])
    cls = boundary_index.classify_point(lon, lat)
    ec = target.setdefault('economic_context', {})
    old_pa = tuple(ec.get('protected_areas') or ())
    if (
        old_pa != cls.protected_areas
        or bool(ec.get('is_conservation_area', False))
        != cls.is_conservation_area
    ):
      changed_count += 1
    ec['inside_region'] = cls.inside_region
    ec['is_conservation_area'] = cls.is_conservation_area
    ec['conservation_status'] = cls.conservation_status
    ec['protected_areas'] = list(cls.protected_areas)
    ec['nearest_protected_area_name'] = cls.nearest_protected_area_name
    ec['nearest_protected_area_km'] = cls.nearest_protected_area_km
    if target.get('verdict') != 'FALSIFIED_REJECTED':
      surviving_total += 1
      if cls.is_conservation_area:
        surviving_in_pa += 1

  with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, allow_nan=False)

  features = [
      {
          'type': 'Feature',
          'geometry': {
              'type': 'Point',
              'coordinates': [t['lon'], t['lat'], t['elevation_m']],
          },
          'properties': t,
      }
      for t in report.get('targets', [])
  ]
  with open(
      os.path.join(output_dir, 'targets.geojson'), 'w', encoding='utf-8'
  ) as f:
    json.dump(
        {'type': 'FeatureCollection', 'features': features},
        f,
        indent=2,
        allow_nan=False,
    )

  return {
      'total_targets': len(report.get('targets', [])),
      'surviving_total': surviving_total,
      'surviving_in_pa': surviving_in_pa,
      'surviving_open': surviving_total - surviving_in_pa,
      'reclassified_targets': changed_count,
  }
