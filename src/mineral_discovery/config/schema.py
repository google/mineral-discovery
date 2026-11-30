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

"""Region-agnostic configuration dataclasses for mineral discovery."""

from collections.abc import Mapping
import dataclasses

from mineral_discovery.geo.grid import GeoBBox


@dataclasses.dataclass(frozen=True)
class SeasonSchedule:
  """Regional dry-season windows and month priorities for open satellite APIs.

  Attributes:
    primary_windows: STAC ISO-8601 datetime ranges for primary clear-sky epoch.
    secondary_windows: Independent prior-year or secondary dry-season STAC
      datetime ranges used for Gate-2 multi-epoch persistence verification.
    sar_cband_datetime: STAC datetime range for Sentinel-1 RTC ascending and
      descending C-band averaging.
    aster_preferred_months: Calendar months (1..12) with minimum snow/cloud for
      ASTER scene ranking (0 penalty).
    aster_shoulder_months: Secondary dry shoulder months (moderate penalty).
    emit_month_priority_tiers: Ordered tuples of calendar months prioritizing
      clear-sky NASA EMIT overpasses (index 0 = highest priority).
  """

  primary_windows: tuple[str, ...] = (
      '2024-10-01T00:00:00Z/2024-11-15T23:59:59Z',
      '2025-10-01T00:00:00Z/2025-11-15T23:59:59Z',
  )
  secondary_windows: tuple[str, ...] = (
      '2023-10-01T00:00:00Z/2023-11-15T23:59:59Z',
      '2022-10-01T00:00:00Z/2022-11-15T23:59:59Z',
      '2025-05-15T00:00:00Z/2025-06-15T23:59:59Z',
  )
  sar_cband_datetime: str = '2024-10-01T00:00:00Z/2025-11-30T23:59:59Z'
  aster_preferred_months: tuple[int, ...] = (10, 11)
  aster_shoulder_months: tuple[int, ...] = (4, 5, 9)
  emit_month_priority_tiers: tuple[tuple[int, ...], ...] = (
      (10, 11, 12),
      (9, 4, 5),
      (1, 2, 3),
      (6, 7, 8),
  )

  def emit_month_priority(self, month: int) -> int:
    """Returns priority tier index (0 = best) for a calendar month."""
    for tier_idx, tier_months in enumerate(self.emit_month_priority_tiers):
      if month in tier_months:
        return tier_idx
    return len(self.emit_month_priority_tiers)


@dataclasses.dataclass(frozen=True)
class CorridorSpec:
  """A named geological corridor bounding box targeted for scanning.

  Attributes:
    corridor_id: Short stable identifier (e.g., 'upper_manang').
    name: Human-readable display name.
    short_name: Concise label used in UI corridor chips.
    admin_unit: Top-level administrative unit (province, state, or region).
    sub_units: Tuple of secondary administrative units (districts/counties).
    bbox: Geographic bounding box in WGS 84 (EPSG:4326).
    geological_setting: Summary of tectonic and lithologic context.
  """

  corridor_id: str
  name: str
  short_name: str
  admin_unit: str
  sub_units: tuple[str, ...]
  bbox: GeoBBox
  geological_setting: str


@dataclasses.dataclass(frozen=True)
class RoadNode:
  """Named roadhead or highway waypoint for hauling-distance context."""

  name: str
  lon: float
  lat: float
  corridor_type: str


@dataclasses.dataclass(frozen=True)
class ProtectedAreaQuery:
  """OpenStreetMap Nominatim polygon query for a conservation area or park."""

  name: str
  category: str
  osm_query: str


@dataclasses.dataclass(frozen=True)
class ProtectedZoneFallback:
  """Approximate bounding box fallback when exact vector polygons are absent."""

  name: str
  category: str
  bbox: GeoBBox


@dataclasses.dataclass(frozen=True)
class RegionConfig:
  """Complete geographic configuration decoupling region metadata from physics.

  Supplying a different JSON config file allows the entire pipeline to run over
  any mountain belt or arid region worldwide with zero Python changes.
  """

  region_id: str
  name: str
  ui_title: str
  country_iso3: str | None
  country_name: str
  default_group: str
  corridors: Mapping[str, CorridorSpec]
  corridor_groups: Mapping[str, tuple[str, ...]]
  seasons: SeasonSchedule
  road_nodes: tuple[RoadNode, ...]
  protected_area_queries: tuple[ProtectedAreaQuery, ...]
  protected_zone_fallbacks: tuple[ProtectedZoneFallback, ...]


@dataclasses.dataclass(frozen=True)
class EconomicContext:
  """Informational access and regulatory context for a candidate location.

  Never used to boost physical mineral prospectivity scores; reported strictly
  for field-feasibility and conservation triage.
  """

  nearest_road_name: str
  nearest_road_km: float
  nearest_road_type: str
  protected_areas: tuple[str, ...]
  inside_region: bool = True
  is_conservation_area: bool = False
  conservation_status: str = 'NON_CONSERVATION'
  nearest_protected_area_name: str = ''
  nearest_protected_area_km: float = 999.0
