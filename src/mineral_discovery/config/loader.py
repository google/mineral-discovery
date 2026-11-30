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

"""JSON region config loader, corridor resolver, and access evaluator."""

from collections.abc import Sequence
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mineral_discovery.config.schema import CorridorSpec
from mineral_discovery.config.schema import EconomicContext
from mineral_discovery.config.schema import ProtectedAreaQuery
from mineral_discovery.config.schema import ProtectedZoneFallback
from mineral_discovery.config.schema import RegionConfig
from mineral_discovery.config.schema import RoadNode
from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.geo.grid import GeoBBox
from mineral_discovery.geo.grid import haversine_km


def _parse_bbox(raw: Sequence[Any], context: str) -> GeoBBox:
  if len(raw) != 4:
    raise ValueError(
        f'{context} bbox must have 4 floats [lon_min, lat_min, lon_max,'
        ' lat_max].'
    )
  lon_min, lat_min, lon_max, lat_max = (float(x) for x in raw)
  if lon_min >= lon_max or lat_min >= lat_max:
    raise ValueError(f'{context} bbox has invalid bounds: {raw!r}')
  return GeoBBox(
      lon_min=lon_min, lat_min=lat_min, lon_max=lon_max, lat_max=lat_max
  )


def _parse_seasons(raw: dict[str, Any] | None) -> SeasonSchedule:
  if not raw:
    return SeasonSchedule()
  defaults = SeasonSchedule()
  raw_tiers = raw.get('emit_month_priority_tiers')
  tiers = (
      tuple(tuple(int(m) for m in tier) for tier in raw_tiers)
      if raw_tiers is not None
      else defaults.emit_month_priority_tiers
  )
  return SeasonSchedule(
      primary_windows=tuple(
          str(w) for w in raw.get('primary_windows', defaults.primary_windows)
      ),
      secondary_windows=tuple(
          str(w)
          for w in raw.get('secondary_windows', defaults.secondary_windows)
      ),
      sar_cband_datetime=str(
          raw.get('sar_cband_datetime', defaults.sar_cband_datetime)
      ),
      aster_preferred_months=tuple(
          int(m)
          for m in raw.get(
              'aster_preferred_months', defaults.aster_preferred_months
          )
      ),
      aster_shoulder_months=tuple(
          int(m)
          for m in raw.get(
              'aster_shoulder_months', defaults.aster_shoulder_months
          )
      ),
      emit_month_priority_tiers=tiers,
  )


def load_region_config(config_path: str | Path) -> RegionConfig:
  """Loads and validates a geographic RegionConfig from a JSON file."""
  path = Path(config_path)
  with path.open('r', encoding='utf-8') as f:
    data = json.load(f)

  raw_corridors = data.get('corridors') or []
  if not raw_corridors:
    raise ValueError(f'Region config {path} must define at least one corridor.')

  corridors: dict[str, CorridorSpec] = {}
  for item in raw_corridors:
    cid = str(item['corridor_id']).strip().lower()
    if not cid:
      raise ValueError(f'Corridor entry missing corridor_id in {path}.')
    if cid in corridors:
      raise ValueError(f'Duplicate corridor_id {cid!r} in {path}.')
    corridors[cid] = CorridorSpec(
        corridor_id=cid,
        name=str(item['name']),
        short_name=str(item.get('short_name') or item['name']),
        admin_unit=str(item.get('admin_unit', '')),
        sub_units=tuple(str(s) for s in item.get('sub_units', ())),
        bbox=_parse_bbox(item['bbox'], f'corridor {cid!r}'),
        geological_setting=str(item.get('geological_setting', '')),
    )

  groups: dict[str, tuple[str, ...]] = {}
  for gname, members in (data.get('corridor_groups') or {}).items():
    gkey = str(gname).strip().lower()
    resolved_members: list[str] = []
    for member in members:
      mkey = str(member).strip().lower()
      if mkey not in corridors:
        raise ValueError(
            f'Corridor group {gname!r} references unknown corridor {member!r}.'
        )
      resolved_members.append(mkey)
    groups[gkey] = tuple(resolved_members)
  if 'all' not in groups:
    groups['all'] = tuple(corridors.keys())

  roads = tuple(
      RoadNode(
          name=str(r['name']),
          lon=float(r['lon']),
          lat=float(r['lat']),
          corridor_type=str(r.get('corridor_type', 'gravel_corridor')),
      )
      for r in data.get('road_nodes') or []
  )

  pa_queries = tuple(
      ProtectedAreaQuery(
          name=str(p['name']),
          category=str(p.get('category', 'CONSERVATION_AREA')),
          osm_query=str(p['osm_query']),
      )
      for p in data.get('protected_area_queries') or []
  )

  pa_fallbacks = tuple(
      ProtectedZoneFallback(
          name=str(z['name']),
          category=str(z.get('category', 'CONSERVATION_AREA')).upper(),
          bbox=_parse_bbox(z['bbox'], f"protected fallback {z['name']!r}"),
      )
      for z in data.get('protected_zone_fallbacks') or []
  )

  raw_iso3 = data.get('country_iso3')
  iso3 = str(raw_iso3).strip().upper() if raw_iso3 else None
  region_name = str(data.get('name') or data['region_id'])

  return RegionConfig(
      region_id=str(data['region_id']).strip().lower(),
      name=region_name,
      ui_title=str(data.get('ui_title') or region_name),
      country_iso3=iso3,
      country_name=str(data.get('country_name') or region_name),
      default_group=str(data.get('default_group') or 'all').strip().lower(),
      corridors=MappingProxyType(corridors),
      corridor_groups=MappingProxyType(groups),
      seasons=_parse_seasons(data.get('seasons')),
      road_nodes=roads,
      protected_area_queries=pa_queries,
      protected_zone_fallbacks=pa_fallbacks,
  )


def resolve_corridors(
    region_config: RegionConfig,
    requested_ids: Sequence[str],
) -> tuple[CorridorSpec, ...]:
  """Resolves corridor IDs or group aliases against a RegionConfig."""
  ids = list(requested_ids) if requested_ids else [region_config.default_group]
  selected: list[CorridorSpec] = []
  seen: set[str] = set()
  for raw_id in ids:
    key = raw_id.strip().lower()
    if key in region_config.corridor_groups:
      keys = region_config.corridor_groups[key]
    elif key in region_config.corridors:
      keys = (key,)
    else:
      valid = ', '.join(
          sorted(
              set(region_config.corridors) | set(region_config.corridor_groups)
          )
      )
      raise ValueError(f'Unknown corridor or group {raw_id!r}. Valid: {valid}')
    for cid in keys:
      if cid not in seen:
        seen.add(cid)
        selected.append(region_config.corridors[cid])
  return tuple(selected)


def evaluate_economic_context(
    lon: float,
    lat: float,
    region_config: RegionConfig | None = None,
    boundary_index: Any = None,
) -> EconomicContext:
  """Computes nearest configured road distance and conservation status."""
  road_nodes = region_config.road_nodes if region_config is not None else ()
  if road_nodes:
    best_node = road_nodes[0]
    best_km = float('inf')
    for node in road_nodes:
      dist_km = haversine_km(lon, lat, node.lon, node.lat)
      if dist_km < best_km:
        best_km = dist_km
        best_node = node
    road_name = best_node.name
    road_km = round(best_km, 2)
    road_type = best_node.corridor_type
  else:
    road_name = 'Not configured'
    road_km = 0.0
    road_type = 'unknown'

  if boundary_index is not None:
    cls = boundary_index.classify_point(lon, lat)
    return EconomicContext(
        nearest_road_name=road_name,
        nearest_road_km=road_km,
        nearest_road_type=road_type,
        protected_areas=cls.protected_areas,
        inside_region=cls.inside_region,
        is_conservation_area=cls.is_conservation_area,
        conservation_status=cls.conservation_status,
        nearest_protected_area_name=cls.nearest_protected_area_name,
        nearest_protected_area_km=cls.nearest_protected_area_km,
    )

  fallbacks = (
      region_config.protected_zone_fallbacks
      if region_config is not None
      else ()
  )
  hits = [zone for zone in fallbacks if zone.bbox.contains(lon, lat)]
  overlaps = tuple(z.name for z in hits)
  if not hits:
    status = 'NON_CONSERVATION'
  elif any(z.category == 'NATIONAL_PARK' for z in hits):
    status = 'NATIONAL_PARK'
  elif any(z.category == 'CONSERVATION_AREA' for z in hits):
    status = 'CONSERVATION_AREA'
  else:
    status = hits[0].category
  return EconomicContext(
      nearest_road_name=road_name,
      nearest_road_km=road_km,
      nearest_road_type=road_type,
      protected_areas=overlaps,
      inside_region=True,
      is_conservation_area=bool(hits),
      conservation_status=status,
  )


def region_metadata_dict(region_config: RegionConfig) -> dict[str, Any]:
  """Serializes non-physics UI metadata for discovery reports and the viewer."""
  return {
      'region_id': region_config.region_id,
      'name': region_config.name,
      'ui_title': region_config.ui_title,
      'country_iso3': region_config.country_iso3,
      'country_name': region_config.country_name,
      'corridor_short_names': {
          cid: c.short_name for cid, c in region_config.corridors.items()
      },
  }
