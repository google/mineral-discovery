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

"""DEM terrain physics: slope, aspect, solar incidence, curvature, and TPI."""

import dataclasses
import math

import numpy as np
from scipy import ndimage


@dataclasses.dataclass(frozen=True)
class TerrainMetrics:
  """Derived DEM physical and structural layers on the target grid."""

  elevation_m: np.ndarray
  slope_deg: np.ndarray
  aspect_deg: np.ndarray
  curvature: np.ndarray
  tpi_m: np.ndarray
  lineament_strength: np.ndarray


def compute_terrain_metrics(
    elevation_m: np.ndarray, pixel_size_m: float
) -> TerrainMetrics:
  """Computes slope, aspect, curvature, TPI, and lineament strength from DEM."""
  elev = np.asarray(elevation_m, dtype=np.float64)
  finite_mask = np.isfinite(elev)
  if not np.any(finite_mask):
    zeros = np.zeros_like(elev, dtype=np.float32)
    return TerrainMetrics(zeros, zeros, zeros, zeros, zeros, zeros)

  fill_val = float(np.nanmedian(elev))
  clean = np.where(finite_mask, elev, fill_val)

  dz_dy, dz_dx = np.gradient(clean, pixel_size_m)
  slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
  slope_deg = np.rad2deg(slope_rad)
  aspect_rad = np.arctan2(dz_dx, dz_dy)
  aspect_deg = (np.rad2deg(aspect_rad) + 360.0) % 360.0

  smooth = ndimage.gaussian_filter(clean, sigma=1.0)
  curvature = -ndimage.laplace(smooth) / max(pixel_size_m, 1.0)

  tpi_sigma = max(2.0, min(15.0, 300.0 / max(pixel_size_m, 1.0)))
  local_mean = ndimage.gaussian_filter(clean, sigma=tpi_sigma)
  tpi_m = clean - local_mean

  d2_y = ndimage.sobel(dz_dy, axis=0)
  d2_x = ndimage.sobel(dz_dx, axis=1)
  d2_xy = ndimage.sobel(dz_dx, axis=0)
  hessian_mag = np.sqrt(d2_x * d2_x + d2_y * d2_y + 2.0 * d2_xy * d2_xy)
  lineament = ndimage.gaussian_filter(hessian_mag, sigma=1.5)

  return TerrainMetrics(
      elevation_m=elev.astype(np.float32),
      slope_deg=np.where(finite_mask, slope_deg, np.nan).astype(np.float32),
      aspect_deg=np.where(finite_mask, aspect_deg, np.nan).astype(np.float32),
      curvature=np.where(finite_mask, curvature, np.nan).astype(np.float32),
      tpi_m=np.where(finite_mask, tpi_m, np.nan).astype(np.float32),
      lineament_strength=np.where(finite_mask, lineament, np.nan).astype(
          np.float32
      ),
  )


def compute_solar_incidence_cos(
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    sun_zenith_deg: float,
    sun_azimuth_deg: float,
) -> np.ndarray:
  """Computes cosine of local solar incidence angle cos(i) on sloped terrain."""
  slope = np.deg2rad(slope_deg)
  aspect = np.deg2rad(aspect_deg)
  zenith = math.radians(sun_zenith_deg)
  azimuth = math.radians(sun_azimuth_deg)
  cos_i = np.cos(slope) * math.cos(zenith) + np.sin(slope) * math.sin(
      zenith
  ) * np.cos(azimuth - aspect)
  return np.clip(cos_i, -1.0, 1.0).astype(np.float32)
