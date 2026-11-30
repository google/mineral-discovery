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

"""First-principles optical mineral spectroscopy and parameter-free scoring.

Implements:
  1. Hard physical bare-rock observability gating (cloud, shadow, snow/ice,
     vegetation, steep-slope, and solar-incidence filtering).
  2. Multi-sensor dimensionless spectral indices for Sentinel-2 L2A (VNIR+SWIR)
     and ASTER L1T (6-band SWIR + 5-band TIR with NASA/METI UCC calibration).
  3. Parameter-free geometric-mean prospectivity scoring in [0, 1] over robust
     MAD-normalized physical ratios (zero fitted weights) across 4 tracks.
  4. Continuum-removed absorption band depth with sunlit continuum floor and
     Spectral Angle Mapper (SAM) matching against USGS Spectral Library v7.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math

from mineral_discovery.physics.endmembers import USGS_ENDMEMBERS
from mineral_discovery.physics.terrain import compute_solar_incidence_cos
from mineral_discovery.physics.terrain import TerrainMetrics
import numpy as np
from scipy import ndimage

_EPS = 1e-6

# Standard NASA/METI ASTER L1T Normal-Gain Unit Conversion Coefficients
# (W / (m^2 * sr * um)) from Abrams (2000) / ASTER User Handbook.
ASTER_SWIR_UCC = (0.2174, 0.0696, 0.0625, 0.0597, 0.0417, 0.0318)
ASTER_SWIR_ESUN = (232.5, 80.32, 74.92, 69.20, 59.82, 57.32)
ASTER_TIR_UCC = (0.006822, 0.006780, 0.006590, 0.005693, 0.005225)

SENTINEL2_BARE_ROCK_SCL = 5


@dataclasses.dataclass(frozen=True)
class GateVerdict:
  """Result of one deterministic physical falsification gate."""

  gate_id: str
  title: str
  status: str
  measured: str
  threshold: str
  rationale: str


@dataclasses.dataclass(frozen=True)
class Sentinel2Stack:
  """Co-registered Sentinel-2 L2A reflectance bands and scene classification."""

  blue: np.ndarray
  green: np.ndarray
  red: np.ndarray
  nir08: np.ndarray
  swir16: np.ndarray
  swir22: np.ndarray
  scl: np.ndarray
  sun_azimuth_deg: float
  sun_zenith_deg: float
  scene_id: str
  acquisition_date: str


@dataclasses.dataclass(frozen=True)
class AsterStack:
  """Co-registered ASTER L1T 6-band SWIR and 5-band TIR radiance/reflectance."""

  swir_reflectance: np.ndarray | None
  tir_radiance: np.ndarray | None
  scene_id: str
  acquisition_date: str


@dataclasses.dataclass(frozen=True)
class ProspectivityResult:
  """Full multi-sensor spectral indices and parameter-free prospectivity maps."""

  bare_rock_mask: np.ndarray
  pegmatite_score: np.ndarray
  hydrothermal_score: np.ndarray
  combined_score: np.ndarray
  raw_indices: Mapping[str, np.ndarray]
  cos_incidence_min: np.ndarray
  mg_carbonate_score: np.ndarray | None = None
  stratiform_iron_score: np.ndarray | None = None


def calibrate_aster_swir(raw_dn: np.ndarray) -> np.ndarray:
  """Converts ASTER L1T SWIR uint8 DN (6, H, W) to apparent reflectance."""
  arr = np.asarray(raw_dn, dtype=np.float32)
  out = np.full_like(arr, np.nan, dtype=np.float32)
  for band_idx, (ucc, esun) in enumerate(
      zip(ASTER_SWIR_UCC, ASTER_SWIR_ESUN, strict=True)
  ):
    valid = arr[band_idx] > 1.0
    radiance = (arr[band_idx] - 1.0) * ucc
    out[band_idx] = np.where(valid, (math.pi * radiance) / esun, np.nan)
  return out


def calibrate_aster_tir(raw_dn: np.ndarray) -> np.ndarray:
  """Converts ASTER L1T TIR uint16 DN (5, H, W) to calibrated radiance."""
  arr = np.asarray(raw_dn, dtype=np.float32)
  out = np.full_like(arr, np.nan, dtype=np.float32)
  for band_idx, ucc in enumerate(ASTER_TIR_UCC):
    valid = arr[band_idx] > 1.0
    out[band_idx] = np.where(valid, (arr[band_idx] - 1.0) * ucc, np.nan)
  return out


def compute_aster_mineral_indices(
    aster: AsterStack,
) -> dict[str, np.ndarray]:
  """Computes Ninomiya (2005) TIR and Rowan & Mars (2003) SWIR band depths."""
  indices: dict[str, np.ndarray] = {}
  if (
      aster.swir_reflectance is not None
      and aster.swir_reflectance.shape[0] >= 6
  ):
    b4, b5, b6, b7, b8, b9 = aster.swir_reflectance[:6]
    indices['aster_rbd5_argillic'] = (b4 + b6) / np.maximum(2.0 * b5, _EPS)
    indices['aster_rbd6_aloh_muscovite'] = (b5 + b7) / np.maximum(
        2.0 * b6, _EPS
    )
    indices['aster_rbd7_boh_tourmaline'] = (b6 + b8) / np.maximum(
        2.0 * b7, _EPS
    )
    indices['aster_rbd8_carbonate'] = (b7 + b9) / np.maximum(2.0 * b8, _EPS)
    indices['aster_aloh_vs_carb'] = indices[
        'aster_rbd6_aloh_muscovite'
    ] / np.maximum(indices['aster_rbd8_carbonate'], _EPS)
    indices['aster_carb_vs_aloh'] = indices[
        'aster_rbd8_carbonate'
    ] / np.maximum(indices['aster_rbd6_aloh_muscovite'], _EPS)
    indices['aster_mg_shift'] = (b6 + b9) / np.maximum(b7 + b8, _EPS)
  if aster.tir_radiance is not None and aster.tir_radiance.shape[0] >= 5:
    l10, l11, l12, l13, l14 = aster.tir_radiance[:5]
    indices['aster_qi_quartz'] = (l11 * l11) / np.maximum(l10 * l12, _EPS)
    indices['aster_ci_carbonate'] = l13 / np.maximum(l14, _EPS)
    indices['aster_si_silica'] = l13 / np.maximum(l12, _EPS)
  return indices


def build_bare_rock_mask(
    s2: Sentinel2Stack,
    terrain: TerrainMetrics,
    max_ndvi: float = 0.18,
    max_ndsi: float = 0.25,
    max_slope_deg: float = 55.0,
    min_cos_incidence: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
  """Applies hard physical observability gates to isolate exposed bare rock."""
  ndvi = (s2.nir08 - s2.red) / np.maximum(s2.nir08 + s2.red, _EPS)
  ndsi = (s2.green - s2.swir16) / np.maximum(s2.green + s2.swir16, _EPS)
  cos_i = compute_solar_incidence_cos(
      terrain.slope_deg,
      terrain.aspect_deg,
      s2.sun_zenith_deg,
      s2.sun_azimuth_deg,
  )

  finite_bands = (
      np.isfinite(s2.blue)
      & np.isfinite(s2.green)
      & np.isfinite(s2.red)
      & np.isfinite(s2.nir08)
      & np.isfinite(s2.swir16)
      & np.isfinite(s2.swir22)
      & np.isfinite(terrain.slope_deg)
      & (s2.blue > 0.01)
      & (s2.swir16 > 0.01)
      & (s2.swir22 > 0.01)
  )
  scl_excluded = (
      (s2.scl == 0)
      | (s2.scl == 1)
      | (s2.scl == 3)
      | (s2.scl == 6)
      | (s2.scl == 8)
      | (s2.scl == 9)
      | (s2.scl == 10)
      | (s2.scl == 11)
  )
  mask = (
      finite_bands
      & ~scl_excluded
      & (ndvi < max_ndvi)
      & (ndsi < max_ndsi)
      & (terrain.slope_deg <= max_slope_deg)
      & (cos_i >= min_cos_incidence)
  )
  return mask, cos_i


def normalize_parameter_free(
    values: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
  """Maps a physical ratio array onto [0, 1] using parameter-free robust z-CDF."""
  arr = np.asarray(values, dtype=np.float64)
  mask = valid_mask & np.isfinite(arr)
  out = np.zeros(arr.shape, dtype=np.float32)
  if not np.any(mask):
    return out
  sample = arr[mask]
  med = float(np.median(sample))
  mad = float(np.median(np.abs(sample - med))) * 1.4826
  if mad < 1e-9:
    std = float(np.std(sample))
    scale = std if std > 1e-9 else 1.0
  else:
    scale = mad
  z_score = np.clip((arr - med) / scale, -6.0, 6.0)
  norm = 0.5 * (1.0 + np.tanh(0.5 * z_score))
  out[mask] = norm[mask].astype(np.float32)
  return out


def parameter_free_geometric_mean(
    ratios: Sequence[np.ndarray], valid_mask: np.ndarray
) -> np.ndarray:
  """Computes the parameter-free geometric mean of bounded [0, 1] ratios."""
  if not ratios:
    return np.zeros(valid_mask.shape, dtype=np.float32)
  prod = np.ones(valid_mask.shape, dtype=np.float64)
  for ratio in ratios:
    prod *= np.clip(np.asarray(ratio, dtype=np.float64), 0.0, 1.0)
  geom = np.power(prod, 1.0 / len(ratios))
  return np.where(valid_mask, geom, 0.0).astype(np.float32)


def _compute_s2_ratios(s2: Sentinel2Stack) -> dict[str, np.ndarray]:
  """Computes dimensionless Sentinel-2 mineralogical ratios."""
  albedo = 0.25 * (s2.blue + s2.green + s2.red + s2.nir08)
  ferric = s2.red / np.maximum(s2.blue, _EPS)
  gossan = s2.swir16 / np.maximum(s2.nir08, _EPS)
  clay_aloh = s2.swir16 / np.maximum(s2.swir22, _EPS)
  felsic_bright = albedo / np.maximum(np.sqrt(np.maximum(ferric, _EPS)), _EPS)
  iron_cf_865 = (0.5 * s2.red + 0.5 * s2.swir16) / np.maximum(s2.nir08, _EPS)
  dark_ironstone = 1.0 / np.maximum(albedo + 0.10, _EPS)
  return {
      's2_albedo': albedo.astype(np.float32),
      's2_ferric_iron': ferric.astype(np.float32),
      's2_gossan': gossan.astype(np.float32),
      's2_clay_aloh': clay_aloh.astype(np.float32),
      's2_felsic_brightness': felsic_bright.astype(np.float32),
      's2_iron_cf_865': iron_cf_865.astype(np.float32),
      's2_dark_ironstone': dark_ironstone.astype(np.float32),
  }


def compute_prospectivity(
    s2_primary: Sentinel2Stack,
    terrain: TerrainMetrics,
    s2_secondary: Sentinel2Stack | None = None,
    aster: AsterStack | None = None,
    max_ndvi: float = 0.18,
    suppress_carbonates: bool = False,
) -> ProspectivityResult:
  """Computes multi-sensor bare-rock mineral prospectivity across 4 tracks."""
  mask1, cos_i1 = build_bare_rock_mask(s2_primary, terrain, max_ndvi=max_ndvi)
  ratios1 = _compute_s2_ratios(s2_primary)

  if s2_secondary is not None:
    mask2, cos_i2 = build_bare_rock_mask(
        s2_secondary, terrain, max_ndvi=max_ndvi
    )
    ratios2 = _compute_s2_ratios(s2_secondary)
    both_valid = mask1 & mask2
    bare_mask = mask1 | mask2
    cos_i_min = np.where(
        both_valid,
        np.minimum(cos_i1, cos_i2),
        np.where(mask1, cos_i1, cos_i2),
    )

    raw: dict[str, np.ndarray] = {}
    for key in ratios1:
      raw[key] = np.where(
          both_valid,
          0.5 * (ratios1[key] + ratios2[key]),
          np.where(mask1, ratios1[key], ratios2[key]),
      ).astype(np.float32)

    delta_aloh = np.abs(ratios1['s2_clay_aloh'] - ratios2['s2_clay_aloh'])
    delta_goss = np.abs(ratios1['s2_gossan'] - ratios2['s2_gossan'])
    delta_ferr = np.abs(ratios1['s2_ferric_iron'] - ratios2['s2_ferric_iron'])
    scale_aloh = max(
        0.05,
        float(np.nanmedian(delta_aloh[both_valid]))
        if np.any(both_valid)
        else 0.1,
    )
    scale_goss = max(
        0.05,
        float(np.nanmedian(delta_goss[both_valid]))
        if np.any(both_valid)
        else 0.1,
    )
    scale_ferr = max(
        0.05,
        float(np.nanmedian(delta_ferr[both_valid]))
        if np.any(both_valid)
        else 0.1,
    )
    persist_peg = np.where(
        both_valid, np.exp(-0.5 * (delta_aloh / scale_aloh)), 0.70
    ).astype(np.float32)
    persist_hydro = np.where(
        both_valid,
        np.exp(
            -0.5
            * (
                0.5 * (delta_goss / scale_goss)
                + 0.5 * (delta_ferr / scale_ferr)
            )
        ),
        0.70,
    ).astype(np.float32)
    raw['seasonal_delta_aloh'] = delta_aloh.astype(np.float32)
    raw['seasonal_delta_gossan'] = delta_goss.astype(np.float32)
  else:
    bare_mask = mask1
    cos_i_min = cos_i1
    raw = dict(ratios1)
    persist_peg = np.ones_like(s2_primary.red, dtype=np.float32)
    persist_hydro = np.ones_like(s2_primary.red, dtype=np.float32)

  bright_clean = np.where(
      bare_mask,
      raw['s2_felsic_brightness'],
      float(np.nanmedian(raw['s2_felsic_brightness'][bare_mask]))
      if np.any(bare_mask)
      else 0.0,
  )
  contact_grad = np.hypot(
      ndimage.sobel(bright_clean, axis=0), ndimage.sobel(bright_clean, axis=1)
  ).astype(np.float32)
  raw['lithologic_contact_grad'] = contact_grad
  raw['lineament_strength'] = terrain.lineament_strength
  raw['tpi_m'] = terrain.tpi_m

  r_felsic = normalize_parameter_free(raw['s2_felsic_brightness'], bare_mask)
  r_oh_s2 = normalize_parameter_free(raw['s2_clay_aloh'], bare_mask)
  r_contact = normalize_parameter_free(contact_grad, bare_mask)
  r_lineament = normalize_parameter_free(terrain.lineament_strength, bare_mask)
  r_struct_peg = parameter_free_geometric_mean(
      (r_contact, r_lineament), bare_mask
  )

  r_ferric = normalize_parameter_free(raw['s2_ferric_iron'], bare_mask)
  r_gossan = normalize_parameter_free(raw['s2_gossan'], bare_mask)
  r_iron_halo = parameter_free_geometric_mean((r_ferric, r_gossan), bare_mask)

  mg_factors: list[np.ndarray] = [r_felsic, r_lineament, persist_peg]

  r_iron_cf = normalize_parameter_free(raw['s2_iron_cf_865'], bare_mask)
  r_dark_fe = normalize_parameter_free(raw['s2_dark_ironstone'], bare_mask)
  iron_factors: list[np.ndarray] = [
      r_ferric,
      r_iron_cf,
      r_dark_fe,
      persist_hydro,
  ]

  peg_factors: list[np.ndarray] = [r_felsic, r_oh_s2, r_struct_peg, persist_peg]
  hydro_factors: list[np.ndarray] = [
      r_iron_halo,
      r_oh_s2,
      r_lineament,
      persist_hydro,
  ]

  has_aster_mg_swir = False
  if aster is not None:
    aster_idx = compute_aster_mineral_indices(aster)
    raw.update(aster_idx)
    if 'aster_rbd6_aloh_muscovite' in aster_idx:
      aster_valid = bare_mask & np.isfinite(
          aster_idx['aster_rbd6_aloh_muscovite']
      )
      if np.sum(aster_valid) >= 16:
        has_aster_mg_swir = True
        r_aster_aloh = normalize_parameter_free(
            aster_idx['aster_rbd6_aloh_muscovite'], aster_valid
        )
        r_aster_boh = normalize_parameter_free(
            aster_idx['aster_rbd7_boh_tourmaline'], aster_valid
        )
        r_aster_arg = normalize_parameter_free(
            aster_idx['aster_rbd5_argillic'], aster_valid
        )
        r_non_carb = normalize_parameter_free(
            aster_idx['aster_aloh_vs_carb'], aster_valid
        )
        peg_factors.append(
            np.where(
                aster_valid,
                parameter_free_geometric_mean(
                    (r_aster_aloh, r_aster_boh, r_non_carb), aster_valid
                ),
                r_oh_s2,
            )
        )
        hydro_factors.append(
            np.where(
                aster_valid,
                parameter_free_geometric_mean(
                    (r_aster_arg, r_aster_aloh), aster_valid
                ),
                r_oh_s2,
            )
        )

        r_rbd8 = normalize_parameter_free(
            aster_idx['aster_rbd8_carbonate'], aster_valid
        )
        r_mg_shift = normalize_parameter_free(
            aster_idx['aster_mg_shift'], aster_valid
        )
        r_carb_vs_aloh = normalize_parameter_free(
            aster_idx['aster_carb_vs_aloh'], aster_valid
        )
        mg_factors.append(
            np.where(
                aster_valid,
                parameter_free_geometric_mean(
                    (r_rbd8, r_mg_shift, r_carb_vs_aloh), aster_valid
                ),
                r_oh_s2,
            )
        )
        iron_factors.append(
            np.where(
                aster_valid,
                normalize_parameter_free(
                    1.0 / np.maximum(aster_idx['aster_rbd8_carbonate'], _EPS),
                    aster_valid,
                ),
                0.5,
            )
        )
    if 'aster_qi_quartz' in aster_idx:
      tir_valid = bare_mask & np.isfinite(aster_idx['aster_qi_quartz'])
      if np.sum(tir_valid) >= 16:
        r_qi = normalize_parameter_free(aster_idx['aster_qi_quartz'], tir_valid)
        r_tir_non_carb = normalize_parameter_free(
            1.0 / np.maximum(aster_idx['aster_ci_carbonate'], _EPS), tir_valid
        )
        peg_factors.append(
            np.where(
                tir_valid,
                parameter_free_geometric_mean(
                    (r_qi, r_tir_non_carb), tir_valid
                ),
                r_felsic,
            )
        )
        r_ci = normalize_parameter_free(
            aster_idx['aster_ci_carbonate'], tir_valid
        )
        r_low_qi = normalize_parameter_free(
            1.0 / np.maximum(aster_idx['aster_qi_quartz'], _EPS), tir_valid
        )
        mg_factors.append(
            np.where(
                tir_valid,
                parameter_free_geometric_mean((r_ci, r_low_qi), tir_valid),
                r_felsic,
            )
        )

  if not has_aster_mg_swir:
    mg_factors.append(r_oh_s2)

  peg_score = parameter_free_geometric_mean(peg_factors, bare_mask)
  hydro_score = parameter_free_geometric_mean(hydro_factors, bare_mask)
  mg_score = parameter_free_geometric_mean(mg_factors, bare_mask)
  iron_score = parameter_free_geometric_mean(iron_factors, bare_mask)

  if (
      suppress_carbonates
      and 'aster_rbd8_carbonate' in raw
      and 'aster_rbd6_aloh_muscovite' in raw
      and 'aster_rbd7_boh_tourmaline' in raw
  ):
    rbd8 = raw['aster_rbd8_carbonate']
    best_oh = np.fmax(
        raw['aster_rbd6_aloh_muscovite'], raw['aster_rbd7_boh_tourmaline']
    )
    carb_excess = np.where(
        np.isfinite(rbd8) & np.isfinite(best_oh) & (rbd8 > 1.03),
        np.maximum(0.0, rbd8 - best_oh - 0.015),
        0.0,
    )
    carb_atten = np.exp(-10.0 * carb_excess).astype(np.float32)
    peg_score = (peg_score * carb_atten).astype(np.float32)

  combined = np.maximum(peg_score, hydro_score).astype(np.float32)
  return ProspectivityResult(
      bare_rock_mask=bare_mask,
      pegmatite_score=peg_score,
      hydrothermal_score=hydro_score,
      combined_score=combined,
      raw_indices=raw,
      cos_incidence_min=cos_i_min.astype(np.float32),
      mg_carbonate_score=mg_score,
      stratiform_iron_score=iron_score,
  )


def continuum_removed_band_depth(
    wavelengths_nm: Sequence[float] | np.ndarray,
    reflectance: Sequence[float] | np.ndarray,
    target_nm: float,
    left_shoulder_nm: float,
    right_shoulder_nm: float,
    min_continuum: float = 0.0,
    min_abs_drop: float = 0.0,
) -> float:
  """Computes linear-continuum-removed absorption band depth at target_nm."""
  wl = np.asarray(wavelengths_nm, dtype=np.float64)
  rfl = np.asarray(reflectance, dtype=np.float64)
  valid = np.isfinite(wl) & np.isfinite(rfl) & (rfl > 0.0)
  if np.sum(valid) < 3:
    return 0.0
  wl = wl[valid]
  rfl = rfl[valid]

  r_left = float(np.interp(left_shoulder_nm, wl, rfl))
  r_right = float(np.interp(right_shoulder_nm, wl, rfl))
  r_target = float(np.interp(target_nm, wl, rfl))

  frac = (target_nm - left_shoulder_nm) / max(
      right_shoulder_nm - left_shoulder_nm, _EPS
  )
  continuum = r_left + frac * (r_right - r_left)
  if continuum <= max(_EPS, min_continuum):
    return 0.0
  abs_drop = continuum - r_target
  if abs_drop < min_abs_drop:
    return 0.0
  return float(np.clip(abs_drop / continuum, 0.0, 1.0))


def spectral_angle_rad(
    spectrum_a: Sequence[float], spectrum_b: Sequence[float]
) -> float:
  """Computes Spectral Angle Mapper (SAM) angle in radians in [0, pi/2]."""
  vec_a = np.asarray(spectrum_a, dtype=np.float64)
  vec_b = np.asarray(spectrum_b, dtype=np.float64)
  valid = np.isfinite(vec_a) & np.isfinite(vec_b)
  if np.sum(valid) < 2:
    return math.pi / 2.0
  a_clean = vec_a[valid]
  b_clean = vec_b[valid]
  denom = float(np.linalg.norm(a_clean) * np.linalg.norm(b_clean))
  if denom <= _EPS:
    return math.pi / 2.0
  cos_theta = float(np.clip(np.dot(a_clean, b_clean) / denom, -1.0, 1.0))
  return math.acos(cos_theta)


def match_best_usgs_endmember(
    s2_spectrum: Sequence[float],
    aster_swir_spectrum: Sequence[float] | None = None,
) -> tuple[str, float]:
  """Matches an observed pixel spectrum against USGS reference endmembers."""
  best_id = 'unknown'
  best_angle = math.pi / 2.0
  has_aster = (
      aster_swir_spectrum is not None
      and len(aster_swir_spectrum) == 6
      and np.all(np.isfinite(aster_swir_spectrum))
  )
  for mineral_id, ref in USGS_ENDMEMBERS.items():
    if has_aster:
      assert aster_swir_spectrum is not None
      obs = tuple(s2_spectrum) + tuple(aster_swir_spectrum)
      target = ref.s2_reflectance + ref.aster_swir_reflectance
    else:
      obs = s2_spectrum
      target = ref.s2_reflectance
    angle = spectral_angle_rad(obs, target)
    if angle < best_angle:
      best_angle = angle
      best_id = mineral_id
  return best_id, round(math.degrees(best_angle), 2)
