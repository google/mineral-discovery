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

"""Pass-1 coarse anomaly seeding with spatial NMS and elevation stratification."""

from collections.abc import Sequence
import math

from mineral_discovery.geo.grid import haversine_km
from mineral_discovery.pipeline.models import CoarseCandidate
import numpy as np
from scipy import ndimage


def extract_coarse_candidates(
    region_id: str,
    mineral_system: str,
    score_map: np.ndarray,
    bare_rock_mask: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    max_candidates: int,
    min_separation_km: float,
    min_score_floor: float,
) -> list[CoarseCandidate]:
  """Extracts spatially distinct Pass-1 anomaly seeds via connected components."""
  valid_vals = score_map[bare_rock_mask & np.isfinite(score_map)]
  if valid_vals.size < 20:
    return []
  p98 = float(np.percentile(valid_vals, 98.0))
  med = float(np.median(valid_vals))
  mad = float(np.median(np.abs(valid_vals - med))) * 1.4826
  threshold = max(min_score_floor, min(p98, med + 2.2 * max(mad, 0.03)))

  hot = bare_rock_mask & (score_map >= threshold)
  labeled, num_features = ndimage.label(hot, structure=np.ones((3, 3)))
  if num_features == 0:
    return []

  raw_clusters: list[tuple[float, CoarseCandidate]] = []
  for comp_id in range(1, num_features + 1):
    ys, xs = np.where(labeled == comp_id)
    area_px = int(ys.size)
    if area_px < 1:
      continue
    vals = score_map[ys, xs]
    best_i = int(np.argmax(vals))
    peak_y, peak_x = int(ys[best_i]), int(xs[best_i])
    peak_score = float(vals[best_i])
    rank_key = peak_score * (1.0 + 0.15 * math.log1p(area_px))
    raw_clusters.append((
        rank_key,
        CoarseCandidate(
            region_id=region_id,
            mineral_system=mineral_system,
            lon=float(lon_grid[peak_y, peak_x]),
            lat=float(lat_grid[peak_y, peak_x]),
            coarse_score=round(peak_score, 4),
            coarse_area_px=area_px,
        ),
    ))

  raw_clusters.sort(key=lambda item: item[0], reverse=True)
  selected: list[CoarseCandidate] = []
  for _, cand in raw_clusters:
    too_close = any(
        haversine_km(cand.lon, cand.lat, kept.lon, kept.lat) < min_separation_km
        for kept in selected
    )
    if too_close:
      continue
    selected.append(cand)
    if len(selected) >= max_candidates:
      break
  return selected


def extract_stratified_coarse_candidates(
    region_id: str,
    mineral_system: str,
    score_map: np.ndarray,
    observable_mask: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    elevation_m: np.ndarray,
    max_candidates: int,
    min_separation_km: float,
    min_score_floor: float,
    stratify_elevation_m: float | None = None,
) -> list[CoarseCandidate]:
  """Extracts Pass-1 seeds with optional lower-vs-upper elevation stratification."""
  if stratify_elevation_m is None or max_candidates <= 1:
    return extract_coarse_candidates(
        region_id=region_id,
        mineral_system=mineral_system,
        score_map=score_map,
        bare_rock_mask=observable_mask,
        lon_grid=lon_grid,
        lat_grid=lat_grid,
        max_candidates=max_candidates,
        min_separation_km=min_separation_km,
        min_score_floor=min_score_floor,
    )

  low_quota = (max_candidates + 1) // 2
  high_quota = max_candidates - low_quota
  low_mask = (
      observable_mask
      & np.isfinite(elevation_m)
      & (elevation_m < stratify_elevation_m)
  )
  high_mask = (
      observable_mask
      & np.isfinite(elevation_m)
      & (elevation_m >= stratify_elevation_m)
  )

  low_cands = extract_coarse_candidates(
      region_id=region_id,
      mineral_system=mineral_system,
      score_map=score_map,
      bare_rock_mask=low_mask,
      lon_grid=lon_grid,
      lat_grid=lat_grid,
      max_candidates=max_candidates,
      min_separation_km=min_separation_km,
      min_score_floor=min_score_floor,
  )
  high_cands = extract_coarse_candidates(
      region_id=region_id,
      mineral_system=mineral_system,
      score_map=score_map,
      bare_rock_mask=high_mask,
      lon_grid=lon_grid,
      lat_grid=lat_grid,
      max_candidates=max_candidates,
      min_separation_km=min_separation_km,
      min_score_floor=min_score_floor,
  )

  selected: list[CoarseCandidate] = []

  def _add_from(pool: Sequence[CoarseCandidate], limit: int) -> None:
    added = 0
    for cand in pool:
      if added >= limit or len(selected) >= max_candidates:
        break
      if any(
          haversine_km(cand.lon, cand.lat, kept.lon, kept.lat)
          < min_separation_km
          for kept in selected
      ):
        continue
      selected.append(cand)
      added += 1

  _add_from(low_cands, low_quota)
  _add_from(high_cands, high_quota)
  _add_from(low_cands, max_candidates)
  _add_from(high_cands, max_candidates)
  return selected
