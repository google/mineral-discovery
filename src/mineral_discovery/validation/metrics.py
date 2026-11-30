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

"""Unbiased spatial ranking statistics for blind mineral validation."""

import math

import numpy as np


def mann_whitney_roc_auc(
    positives: np.ndarray, negatives: np.ndarray
) -> float | None:
  """Computes exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
  pos = np.asarray(positives, dtype=np.float64)
  neg = np.asarray(negatives, dtype=np.float64)
  pos = pos[np.isfinite(pos)]
  neg = neg[np.isfinite(neg)]
  n_pos = pos.size
  n_neg = neg.size
  if n_pos == 0 or n_neg == 0:
    return None
  combined = np.concatenate([pos, neg])
  order = np.argsort(combined, kind='mergesort')
  sorted_vals = combined[order]
  ranks = np.empty(combined.size, dtype=np.float64)
  i = 0
  n = combined.size
  while i < n:
    j = i + 1
    while j < n and sorted_vals[j] == sorted_vals[i]:
      j += 1
    avg_rank = 0.5 * (i + j - 1) + 1.0
    ranks[order[i:j]] = avg_rank
    i = j
  pos_rank_sum = float(np.sum(ranks[:n_pos]))
  u_stat = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
  return float(u_stat / (n_pos * n_neg))


def geodesic_km_grid(
    lon_grid: np.ndarray, lat_grid: np.ndarray, lon: float, lat: float
) -> np.ndarray:
  """Computes approximate local geodesic distance (km) from (lon, lat)."""
  cos_lat = math.cos(math.radians(lat))
  dlat_km = (lat_grid - lat) * 111.132
  dlon_km = (lon_grid - lon) * 111.320 * cos_lat
  return np.hypot(dlat_km, dlon_km)


def raster_lon_lat_grids(
    bbox_arr: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, float]:
  """Reconstructs WGS84 pixel-center grids matching geo.grid.make_wgs84_grid."""
  lon_min, lat_min, lon_max, lat_max = [float(x) for x in bbox_arr]
  h, w = shape
  dlon = (lon_max - lon_min) / max(w, 1)
  dlat = (lat_max - lat_min) / max(h, 1)
  lons = np.linspace(lon_min + 0.5 * dlon, lon_max - 0.5 * dlon, w)
  lats = np.linspace(lat_max - 0.5 * dlat, lat_min + 0.5 * dlat, h)
  lon_grid, lat_grid = np.meshgrid(lons, lats)
  pixel_m = dlat * 111132.0
  return lon_grid, lat_grid, pixel_m


def sample_matched_disc_distribution(
    score_map: np.ndarray,
    observable_mask: np.ndarray,
    valid_region_mask: np.ndarray,
    radius_px: float,
    rng: np.random.Generator,
    n_samples: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Samples matched-radius discs to build an unbiased null distribution."""
  h, w = score_map.shape
  r_int = max(1, int(math.ceil(radius_px)))
  dy, dx = np.mgrid[-r_int : r_int + 1, -r_int : r_int + 1]
  kernel = (dy * dy + dx * dx) <= (radius_px * radius_px)

  obs_coords = np.argwhere(observable_mask)
  reg_coords = np.argwhere(valid_region_mask)

  def _eval_disc(cy: int, cx: int) -> tuple[float, float] | None:
    y0, y1 = max(0, cy - r_int), min(h, cy + r_int + 1)
    x0, x1 = max(0, cx - r_int), min(w, cx + r_int + 1)
    ky0 = y0 - (cy - r_int)
    ky1 = ky0 + (y1 - y0)
    kx0 = x0 - (cx - r_int)
    kx1 = kx0 + (x1 - x0)
    sub_mask = observable_mask[y0:y1, x0:x1] & kernel[ky0:ky1, kx0:kx1]
    if not np.any(sub_mask):
      return None
    vals = score_map[y0:y1, x0:x1][sub_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
      return None
    return float(np.max(vals)), float(np.percentile(vals, 90.0))

  obs_maxes: list[float] = []
  obs_p90s: list[float] = []
  if obs_coords.shape[0] > 0:
    idxs = rng.integers(0, obs_coords.shape[0], size=n_samples)
    for idx in idxs:
      res = _eval_disc(int(obs_coords[idx, 0]), int(obs_coords[idx, 1]))
      if res is not None:
        obs_maxes.append(res[0])
        obs_p90s.append(res[1])

  uncond_maxes: list[float] = []
  if reg_coords.shape[0] > 0:
    idxs = rng.integers(0, reg_coords.shape[0], size=n_samples)
    for idx in idxs:
      res = _eval_disc(int(reg_coords[idx, 0]), int(reg_coords[idx, 1]))
      uncond_maxes.append(res[0] if res is not None else 0.0)

  return (
      np.asarray(obs_maxes, dtype=np.float64),
      np.asarray(obs_p90s, dtype=np.float64),
      np.asarray(uncond_maxes, dtype=np.float64),
  )
