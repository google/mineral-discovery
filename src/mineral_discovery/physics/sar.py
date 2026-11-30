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

"""Dual-frequency sub-canopy SAR structural geophysics for forested terrains.

Extracts canopy-penetrating geological structure using open public SAR data:
  - L-band (23.6 cm) ALOS-2 PALSAR-2 dual-pol (HH, HV, mask, local incidence)
  - C-band (5.6 cm) Sentinel-1 RTC dual-pol (VV, VH, ascending + descending)

All scoring uses strictly parameter-free robust MAD-tanh normalization and
parameter-free geometric means over bounded [0, 1] physical ratios.
"""

import dataclasses

from mineral_discovery.physics import spectral
from mineral_discovery.physics.terrain import TerrainMetrics
import numpy as np
from scipy import ndimage

_EPS = 1e-6


@dataclasses.dataclass(frozen=True)
class SarStack:
  """Co-registered dual-frequency L-band + C-band SAR backscatter stack."""

  lband_hh_db: np.ndarray
  lband_hv_db: np.ndarray
  lband_valid_mask: np.ndarray
  lband_linci_deg: np.ndarray | None = None
  cband_vv_db: np.ndarray | None = None
  cband_vh_db: np.ndarray | None = None
  cband_valid_mask: np.ndarray | None = None
  lband_scene_id: str = 'unknown'
  cband_scene_id: str = 'none'
  nisar_granule_count: int = 0


@dataclasses.dataclass(frozen=True)
class SarStructuralResult:
  """Sub-canopy structural prospectivity derived from dual-frequency SAR."""

  sar_valid_mask: np.ndarray
  sar_structural_score: np.ndarray
  lineament_index: np.ndarray
  fault_intersection_index: np.ndarray
  bedrock_penetration_index: np.ndarray
  copol_dominance_db: np.ndarray
  l_minus_c_penetration_db: np.ndarray | None
  raw_indices: dict[str, np.ndarray]


@dataclasses.dataclass(frozen=True)
class MultiModalFusionResult:
  """Fused multi-modal (optical bare-rock + sub-canopy SAR) prospectivity."""

  observable_mask: np.ndarray
  pegmatite_score: np.ndarray
  hydrothermal_score: np.ndarray
  combined_score: np.ndarray
  sar_structural_score: np.ndarray
  sar_valid_mask: np.ndarray


def calibrate_palsar_dn_to_db(
    dn: np.ndarray,
    cf_db: float = -83.0,
    nodata: float = 1.0,
) -> np.ndarray:
  """Converts JAXA ALOS PALSAR-2 uint16 DN to radiometric gamma0 in dB."""
  arr = np.asarray(dn, dtype=np.float64)
  valid = np.isfinite(arr) & (arr > nodata) & (arr > 0.0)
  out = np.full(arr.shape, np.nan, dtype=np.float32)
  if np.any(valid):
    out[valid] = (20.0 * np.log10(arr[valid]) + cf_db).astype(np.float32)
  return out


def linear_gamma0_to_db(
    linear: np.ndarray,
    nodata: float = -32768.0,
    min_linear: float = 1e-6,
) -> np.ndarray:
  """Converts linear Sentinel-1 RTC gamma0 float32 values to dB."""
  arr = np.asarray(linear, dtype=np.float64)
  valid = np.isfinite(arr) & (arr != nodata) & (arr >= min_linear)
  out = np.full(arr.shape, np.nan, dtype=np.float32)
  if np.any(valid):
    out[valid] = (10.0 * np.log10(arr[valid])).astype(np.float32)
  return out


def _clean_fill(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
  a = np.asarray(arr, dtype=np.float64)
  fin = valid_mask & np.isfinite(a)
  if not np.any(fin):
    return np.zeros(a.shape, dtype=np.float64)
  med = float(np.median(a[fin]))
  return np.where(fin, a, med)


def _multiscale_hessian_magnitude(
    field: np.ndarray, sigmas: tuple[float, ...] = (1.5, 3.5)
) -> np.ndarray:
  accum = np.zeros(field.shape, dtype=np.float64)
  for sigma in sigmas:
    s = max(float(sigma), 0.75)
    gxx = ndimage.gaussian_filter(field, sigma=s, order=(0, 2)) * (s * s)
    gyy = ndimage.gaussian_filter(field, sigma=s, order=(2, 0)) * (s * s)
    gxy = ndimage.gaussian_filter(field, sigma=s, order=(1, 1)) * (s * s)
    accum += np.sqrt(gxx * gxx + gyy * gyy + 2.0 * gxy * gxy)
  return (accum / max(len(sigmas), 1)).astype(np.float32)


def _fault_intersection_energy(
    field: np.ndarray,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
) -> np.ndarray:
  """Computes Noble/Harris harmonic-mean structure-tensor intersection energy."""
  gx = ndimage.gaussian_filter(field, sigma=grad_sigma, order=(0, 1))
  gy = ndimage.gaussian_filter(field, sigma=grad_sigma, order=(1, 0))
  jxx = ndimage.gaussian_filter(gx * gx, sigma=window_sigma)
  jyy = ndimage.gaussian_filter(gy * gy, sigma=window_sigma)
  jxy = ndimage.gaussian_filter(gx * gy, sigma=window_sigma)
  det = np.maximum(jxx * jyy - jxy * jxy, 0.0)
  trace = np.maximum(jxx + jyy, _EPS)
  return np.sqrt(det / trace).astype(np.float32)


def compute_sar_structural_prospectivity(
    sar: SarStack,
    terrain: TerrainMetrics,
    pixel_size_m: float,
    region_mask: np.ndarray | None = None,
    min_slope_deg: float = 5.0,
    max_slope_deg: float = 55.0,
) -> SarStructuralResult:
  """Computes canopy-penetrating structural prospectivity from L+C SAR."""
  sar_valid = (
      np.asarray(sar.lband_valid_mask, dtype=bool)
      & np.isfinite(sar.lband_hh_db)
      & np.isfinite(sar.lband_hv_db)
      & np.isfinite(terrain.slope_deg)
      & (terrain.slope_deg >= min_slope_deg)
      & (terrain.slope_deg <= max_slope_deg)
  )
  if sar.lband_linci_deg is not None:
    linci = np.asarray(sar.lband_linci_deg, dtype=np.float64)
    linci_ok = (~np.isfinite(linci)) | ((linci >= 15.0) & (linci <= 72.0))
    sar_valid = sar_valid & linci_ok
  if region_mask is not None:
    sar_valid = sar_valid & np.asarray(region_mask, dtype=bool)

  shape = sar.lband_hh_db.shape
  if int(np.sum(sar_valid)) < 25:
    zeros = np.zeros(shape, dtype=np.float32)
    return SarStructuralResult(
        sar_valid_mask=sar_valid,
        sar_structural_score=zeros,
        lineament_index=zeros,
        fault_intersection_index=zeros,
        bedrock_penetration_index=zeros,
        copol_dominance_db=zeros,
        l_minus_c_penetration_db=None,
        raw_indices={},
    )

  hh_clean = _clean_fill(sar.lband_hh_db, sar_valid)
  hv_clean = _clean_fill(sar.lband_hv_db, sar_valid)
  hh_despeck = ndimage.median_filter(hh_clean, size=3)
  hv_despeck = ndimage.median_filter(hv_clean, size=3)

  s_fine = max(1.0, min(4.0, 180.0 / max(pixel_size_m, 10.0)))
  s_broad = max(2.2, min(8.0, 420.0 / max(pixel_size_m, 10.0)))

  l_lineament = _multiscale_hessian_magnitude(
      hh_despeck, sigmas=(s_fine, s_broad)
  )
  has_cband = (
      sar.cband_vv_db is not None
      and sar.cband_valid_mask is not None
      and int(np.sum(sar_valid & sar.cband_valid_mask)) >= 25
  )
  l_minus_c_db: np.ndarray | None = None
  if has_cband:
    assert sar.cband_vv_db is not None
    assert sar.cband_valid_mask is not None
    c_valid = (
        sar_valid
        & np.asarray(sar.cband_valid_mask, dtype=bool)
        & np.isfinite(sar.cband_vv_db)
    )
    vv_clean = _clean_fill(sar.cband_vv_db, c_valid)
    vv_despeck = ndimage.median_filter(vv_clean, size=3)
    c_lineament = _multiscale_hessian_magnitude(
        vv_despeck, sigmas=(s_fine, s_broad)
    )
    r_l_lin = spectral.normalize_parameter_free(l_lineament, sar_valid)
    r_c_lin = spectral.normalize_parameter_free(c_lineament, c_valid)
    r_lineament = np.where(
        c_valid,
        spectral.parameter_free_geometric_mean((r_l_lin, r_c_lin), c_valid),
        r_l_lin,
    ).astype(np.float32)
    l_minus_c_db = np.where(c_valid, hh_despeck - vv_despeck, np.nan).astype(
        np.float32
    )
    lineament_raw = np.where(
        c_valid, 0.5 * (l_lineament + c_lineament), l_lineament
    ).astype(np.float32)
  else:
    r_lineament = spectral.normalize_parameter_free(l_lineament, sar_valid)
    lineament_raw = l_lineament

  inter_l = _fault_intersection_energy(
      hh_despeck, grad_sigma=s_fine, window_sigma=s_broad
  )
  elev_clean = _clean_fill(terrain.elevation_m, sar_valid)
  elev_std = max(float(np.std(elev_clean[sar_valid])), 1.0)
  inter_dem = _fault_intersection_energy(
      elev_clean / elev_std, grad_sigma=s_fine, window_sigma=s_broad
  )
  r_inter_l = spectral.normalize_parameter_free(inter_l, sar_valid)
  r_inter_dem = spectral.normalize_parameter_free(inter_dem, sar_valid)
  r_intersection = spectral.parameter_free_geometric_mean(
      (r_inter_l, r_inter_dem), sar_valid
  )

  copol_dom_db = (hh_despeck - hv_despeck).astype(np.float32)
  r_hh_energy = spectral.normalize_parameter_free(hh_despeck, sar_valid)
  r_copol_dom = spectral.normalize_parameter_free(copol_dom_db, sar_valid)
  if l_minus_c_db is not None:
    c_valid_mask = sar_valid & np.isfinite(l_minus_c_db)
    r_l_vs_c = spectral.normalize_parameter_free(l_minus_c_db, c_valid_mask)
    r_bedrock_pen = np.where(
        c_valid_mask,
        spectral.parameter_free_geometric_mean(
            (r_hh_energy, r_copol_dom, r_l_vs_c), c_valid_mask
        ),
        spectral.parameter_free_geometric_mean(
            (r_hh_energy, r_copol_dom), sar_valid
        ),
    ).astype(np.float32)
  else:
    r_bedrock_pen = spectral.parameter_free_geometric_mean(
        (r_hh_energy, r_copol_dom), sar_valid
    )

  r_dem_lin = spectral.normalize_parameter_free(
      terrain.lineament_strength, sar_valid
  )
  sar_score = spectral.parameter_free_geometric_mean(
      (r_lineament, r_intersection, r_bedrock_pen, r_dem_lin), sar_valid
  )

  raw_indices: dict[str, np.ndarray] = {
      'sar_lband_hh_db': (
          np.where(sar_valid, hh_despeck, np.nan).astype(np.float32)
      ),
      'sar_lband_hv_db': (
          np.where(sar_valid, hv_despeck, np.nan).astype(np.float32)
      ),
      'sar_copol_dominance_db': (
          np.where(sar_valid, copol_dom_db, np.nan).astype(np.float32)
      ),
      'sar_lineament_raw': (
          np.where(sar_valid, lineament_raw, np.nan).astype(np.float32)
      ),
      'sar_fault_intersection': (
          np.where(sar_valid, inter_l, np.nan).astype(np.float32)
      ),
  }
  if l_minus_c_db is not None:
    raw_indices['sar_l_minus_c_db'] = l_minus_c_db

  return SarStructuralResult(
      sar_valid_mask=sar_valid,
      sar_structural_score=sar_score,
      lineament_index=r_lineament,
      fault_intersection_index=r_intersection,
      bedrock_penetration_index=r_bedrock_pen,
      copol_dominance_db=np.where(sar_valid, copol_dom_db, np.nan).astype(
          np.float32
      ),
      l_minus_c_penetration_db=l_minus_c_db,
      raw_indices=raw_indices,
  )


def _diffuse_optical_window_context(
    opt_score: np.ndarray,
    bare_mask: np.ndarray,
    pixel_size_m: float,
    diffusion_radius_m: float = 1500.0,
    neutral_prior: float = 0.50,
    prior_weight: float = 0.05,
) -> np.ndarray:
  """Diffuses exposed bare-rock alteration context into adjacent forested slopes."""
  sigma_px = max(1.0, diffusion_radius_m / max(pixel_size_m, 10.0))
  valid_opt = bare_mask & np.isfinite(opt_score) & (opt_score > 0.0)
  w_map = valid_opt.astype(np.float64)
  s_map = np.where(valid_opt, np.asarray(opt_score, dtype=np.float64), 0.0)
  num = ndimage.gaussian_filter(s_map, sigma=sigma_px)
  den = ndimage.gaussian_filter(w_map, sigma=sigma_px)
  context = (num + neutral_prior * prior_weight) / (den + prior_weight)
  return np.clip(context, 0.0, 1.0).astype(np.float32)


def fuse_single_track_with_sar(
    optical_score: np.ndarray,
    bare_rock_mask: np.ndarray,
    sar_result: SarStructuralResult,
    pixel_size_m: float,
    region_mask: np.ndarray | None = None,
) -> np.ndarray:
  """Fuses any single optical mineral track with sub-canopy SAR structure."""
  bare = np.asarray(bare_rock_mask, dtype=bool)
  sar_ok = np.asarray(sar_result.sar_valid_mask, dtype=bool)
  if region_mask is not None:
    rm = np.asarray(region_mask, dtype=bool)
    bare = bare & rm
    sar_ok = sar_ok & rm
  s_sar = np.clip(
      np.nan_to_num(sar_result.sar_structural_score, nan=0.0), 0.0, 1.0
  ).astype(np.float64)
  opt_a = np.clip(np.nan_to_num(optical_score, nan=0.0), 0.0, 1.0).astype(
      np.float64
  )
  ctx = _diffuse_optical_window_context(opt_a, bare, pixel_size_m)
  both = bare & sar_ok
  only_opt = bare & ~sar_ok
  only_sar = (~bare) & sar_ok
  out = np.zeros(opt_a.shape, dtype=np.float64)
  out[both] = np.power(np.maximum(opt_a[both], _EPS), 0.8) * np.power(
      np.maximum(s_sar[both], _EPS), 0.2
  )
  out[only_opt] = opt_a[only_opt]
  out[only_sar] = np.sqrt(
      np.maximum(s_sar[only_sar], 0.0) * np.maximum(ctx[only_sar], 0.0)
  )
  if region_mask is not None:
    out = np.where(region_mask, out, np.nan)
  return out.astype(np.float32)


def fuse_optical_and_sar(
    optical_peg: np.ndarray,
    optical_hyd: np.ndarray,
    bare_rock_mask: np.ndarray,
    sar_result: SarStructuralResult,
    pixel_size_m: float,
    region_mask: np.ndarray | None = None,
) -> MultiModalFusionResult:
  """Fuses optical bare-rock scores with sub-canopy SAR structural scores."""
  bare = np.asarray(bare_rock_mask, dtype=bool)
  sar_ok = np.asarray(sar_result.sar_valid_mask, dtype=bool)
  if region_mask is not None:
    rm = np.asarray(region_mask, dtype=bool)
    bare = bare & rm
    sar_ok = sar_ok & rm
  observable = bare | sar_ok
  fused_peg = fuse_single_track_with_sar(
      optical_peg, bare, sar_result, pixel_size_m, region_mask=region_mask
  )
  fused_hyd = fuse_single_track_with_sar(
      optical_hyd, bare, sar_result, pixel_size_m, region_mask=region_mask
  )
  combined = np.fmax(fused_peg, fused_hyd).astype(np.float32)
  return MultiModalFusionResult(
      observable_mask=observable,
      pegmatite_score=fused_peg,
      hydrothermal_score=fused_hyd,
      combined_score=combined,
      sar_structural_score=np.where(
          region_mask if region_mask is not None else np.ones_like(bare),
          sar_result.sar_structural_score,
          np.nan,
      ).astype(np.float32),
      sar_valid_mask=sar_ok,
  )
