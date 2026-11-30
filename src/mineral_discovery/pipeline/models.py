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

"""Core pipeline configuration and output data models."""

from collections.abc import Mapping, Sequence
import dataclasses

from mineral_discovery.config.schema import EconomicContext
from mineral_discovery.physics.spectral import GateVerdict
from mineral_discovery.sensors.base import EmitGranuleRef

ALL_MINERAL_TRACKS: tuple[str, ...] = (
    'pegmatite_leucogranite',
    'hydrothermal_alteration',
    'mg_carbonate_talc',
    'stratiform_iron',
)


def resolve_tracks(raw_tracks: Sequence[str]) -> tuple[str, ...]:
  """Resolves user-requested mineral track names or 'all4'."""
  resolved: list[str] = []
  for item in raw_tracks:
    key = item.strip().lower()
    if key in ('all', 'all4'):
      for track in ALL_MINERAL_TRACKS:
        if track not in resolved:
          resolved.append(track)
    elif key in ALL_MINERAL_TRACKS:
      if key not in resolved:
        resolved.append(key)
    else:
      raise ValueError(
          f'Unknown mineral track: {item!r}. Valid: {ALL_MINERAL_TRACKS}'
      )
  return tuple(resolved) or ALL_MINERAL_TRACKS[:2]


@dataclasses.dataclass(frozen=True)
class DiscoveryConfig:
  """Configuration for the multi-pass mineral discovery loop."""

  coarse_pixel_size_m: float = 160.0
  fine_pixel_size_m: float = 20.0
  drill_half_width_km: float = 1.5
  candidates_per_track: int = 5
  min_separation_km: float = 2.5
  min_score_floor: float = 0.52
  include_aster_coarse: bool = True
  query_emit_cmr: bool = True
  coarse_max_ndvi: float = 0.18
  fine_max_ndvi: float = 0.18
  enable_sar_fusion: bool = False
  suppress_pass1_carbonates: bool = False
  stratify_elevation_m: float | None = None
  tracks: tuple[str, ...] = (
      'pegmatite_leucogranite',
      'hydrothermal_alteration',
  )


@dataclasses.dataclass(frozen=True)
class CoarseCandidate:
  """Pass-1 candidate anomaly seed queued for Pass-2 drill-down."""

  region_id: str
  mineral_system: str
  lon: float
  lat: float
  coarse_score: float
  coarse_area_px: int


@dataclasses.dataclass(frozen=True)
class CandidateTarget:
  """Fully verified (or falsified) Pass-2 mineral anomaly dossier."""

  target_id: str
  region_id: str
  region_name: str
  mineral_system: str
  verdict: str
  lon: float
  lat: float
  fine_score: float
  coarse_score: float
  elevation_m: float
  slope_deg: float
  tpi_m: float
  outcrop_area_m2: float
  mad_z_score: float
  best_usgs_match: str
  best_usgs_sam_deg: float
  s2_spectrum: tuple[float, ...]
  aster_swir_spectrum: tuple[float, ...] | None
  aster_tir_indices: Mapping[str, float]
  gates: tuple[GateVerdict, ...]
  economic_context: EconomicContext
  emit_granules: tuple[EmitGranuleRef, ...]
  rgb_thumbnail_relpath: str
  swir_thumbnail_relpath: str
  scenes_used: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class RegionScanSummary:
  """Summary statistics for a single scanned geological corridor."""

  region_id: str
  name: str
  province: str
  bbox: tuple[float, float, float, float]
  area_km2: float
  bare_rock_fraction: float
  s2_post_scene: str
  s2_pre_scene: str
  aster_scene: str
  verified_count: int
  provisional_count: int
  falsified_count: int
  raster_npz_relpath: str
