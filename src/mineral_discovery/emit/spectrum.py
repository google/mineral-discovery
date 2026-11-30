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

"""NASA EMIT 285-band hyperspectral continuum analysis and Gate-6 verifier."""

from collections.abc import Sequence
import dataclasses
import math

from mineral_discovery.physics import spectral
from mineral_discovery.physics.spectral import GateVerdict
import numpy as np

# First-principles sunlit continuum floors for orbital 60 m spectroscopy.
# Below these reflectance levels, topographic cliff shadow amplifies noise in
# relative band depths (1 - R/C) and diffuse blue sky light fools Tetracorder
# into spurious blue-mineral matches.
MIN_SUNLIT_SWIR_CONTINUUM = 0.080
MIN_SUNLIT_VNIR_CONTINUUM = 0.065
MIN_ABS_REFLECTANCE_DROP = 0.005

_CARBONATE_KEYWORDS = (
    'calcite',
    'dolomite',
    'carbonate',
    'aragonite',
    'magnesite',
)
_PEGMATITE_MICA_KEYWORDS = (
    'muscovite',
    'muscov',
    'musc',
    'illite',
    'mica',
    'lepidolite',
    'tourmaline',
    'kaolinite',
    'kaol',
    'montmorillonite',
    'montmor',
    'chlorite',
    'biotite',
    'pyrophyllite',
    'beryl',
)
_HYDROTHERMAL_G1_KEYWORDS = (
    'hematite',
    'goethite',
    'jarosite',
    'ferrihydrite',
    'iron',
    'limonite',
)
_HYDROTHERMAL_G2_KEYWORDS = (
    'kaolinite',
    'kaol',
    'alunite',
    'dickite',
    'pyrophyllite',
    'muscovite',
    'muscov',
    'musc',
    'illite',
    'sericite',
    'chlorite',
    'gypsum',
    'jarosite',
    'montmorillonite',
    'montmor',
    'smectite',
    'epidote',
)
_MG_INDUSTRIAL_G2_KEYWORDS = (
    'magnesite',
    'talc',
    'dolomite',
    'gypsum',
    'tremolite',
    'serpentine',
    'antigorite',
    'chrysotile',
    'brucite',
    'actinolite',
    'saponite',
)
_STRATIFORM_IRON_G1_KEYWORDS = (
    'hematite',
    'nanohematite',
    'goethite',
    'limonite',
    'magnetite',
    'ferrihydrite',
    'jarosite',
)


@dataclasses.dataclass(frozen=True)
class EmitVerificationResult:
  """Complete NASA EMIT 285-band + JPL Tetracorder verification dossier."""

  granule_id: str
  acquisition_date: str
  wavelengths_nm: tuple[float, ...]
  reflectance: tuple[float | None, ...]
  good_wavelengths: tuple[int, ...]
  ndsi: float
  ndvi: float
  bd_fe_880: float
  bd_argillic_2165: float
  bd_aloh_2200: float
  bd_boh_feoh_2250: float
  bd_carbonate_2335: float
  swir_min_nm: float | None
  jpl_group1_mineral: str
  jpl_group1_depth: float
  jpl_group2_mineral: str
  jpl_group2_depth: float
  gate_verdict: GateVerdict
  overpasses_checked: int
  veg_fraction_unmixed: float = 0.0
  bd_magnesite_2300: float = 0.0
  bd_talc_2315: float = 0.0
  bd_dolomite_2320: float = 0.0
  bd_gypsum_1750: float = 0.0
  carb_min_nm: float | None = None
  fe_min_nm: float | None = None
  swir_continuum: float = 0.0
  vnir_continuum: float = 0.0
  is_shadow: bool = False


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
  low = text.lower()
  return any(kw in low for kw in keywords)


def unmix_partial_vegetation(
    wavelengths_nm: np.ndarray,
    obs_rfl: np.ndarray,
    good_wavelengths: np.ndarray,
    local_veg_rfl: np.ndarray,
    bare_ndvi_ref: float = 0.05,
    max_veg_fraction: float = 0.65,
) -> tuple[np.ndarray, float]:
  """Strips partial canopy mixing using an empirical local forest spectrum."""
  del bare_ndvi_ref
  wl = np.asarray(wavelengths_nm, dtype=np.float64)
  obs = np.asarray(obs_rfl, dtype=np.float64)
  veg = np.asarray(local_veg_rfl, dtype=np.float64)
  good = np.asarray(good_wavelengths, dtype=np.int32)

  valid_both = (
      (good == 1)
      & np.isfinite(obs)
      & np.isfinite(veg)
      & (obs > 0.002)
      & (veg > 0.002)
  )
  if int(np.sum(valid_both)) < 100:
    return obs, 0.0

  idx_665 = int(np.argmin(np.abs(wl - 665.0)))
  idx_680 = int(np.argmin(np.abs(wl - 680.0)))
  idx_780 = int(np.argmin(np.abs(wl - 780.0)))
  idx_865 = int(np.argmin(np.abs(wl - 865.0)))
  if not (
      valid_both[idx_665]
      and valid_both[idx_680]
      and valid_both[idx_780]
      and valid_both[idx_865]
  ):
    return obs, 0.0

  ndvi_obs = float(
      (obs[idx_865] - obs[idx_665]) / max(obs[idx_865] + obs[idx_665], 1e-6)
  )
  ndvi_veg = float(
      (veg[idx_865] - veg[idx_665]) / max(veg[idx_865] + veg[idx_665], 1e-6)
  )
  if ndvi_obs <= 0.20 or ndvi_obs > 0.55 or ndvi_veg < 0.55:
    return obs, 0.0
  if ndvi_obs >= ndvi_veg - 0.08:
    return obs, 0.0

  jump_obs = float(obs[idx_780] - obs[idx_680])
  jump_veg = float(veg[idx_780] - veg[idx_680])
  if jump_veg < 0.10 or jump_obs <= 0.015:
    return obs, 0.0

  f_veg = float(
      np.clip(
          (jump_obs - 0.015) / max(jump_veg - 0.015, 0.08),
          0.0,
          max_veg_fraction,
      )
  )
  if f_veg <= 0.05:
    return obs, 0.0

  rock = (obs - f_veg * veg) / (1.0 - f_veg)
  rock = np.where((rock > 0.002) & (rock < 1.25), rock, np.nan)
  if int(np.sum((good == 1) & np.isfinite(rock))) < 100:
    return obs, 0.0
  return rock, f_veg


def _find_window_min_nm(
    clean_wl: np.ndarray,
    clean_rfl: np.ndarray,
    lo_nm: float,
    hi_nm: float,
    left_anchor_nm: float,
    right_anchor_nm: float,
    min_continuum: float,
    min_depth: float,
    min_points: int,
) -> float | None:
  sel = (clean_wl >= lo_nm) & (clean_wl <= hi_nm)
  if int(np.sum(sel)) < min_points:
    return None
  ww = clean_wl[sel]
  rr = clean_rfl[sel]
  r_l = float(np.interp(left_anchor_nm, clean_wl, clean_rfl))
  r_r = float(np.interp(right_anchor_nm, clean_wl, clean_rfl))
  span = max(right_anchor_nm - left_anchor_nm, 1e-6)
  cont = r_l + ((ww - left_anchor_nm) / span) * (r_r - r_l)
  depths = np.where(
      (cont >= min_continuum) & ((cont - rr) >= MIN_ABS_REFLECTANCE_DROP),
      1.0 - rr / np.maximum(cont, 1e-6),
      0.0,
  )
  best_i = int(np.argmax(depths))
  if float(depths[best_i]) >= min_depth:
    return round(float(ww[best_i]), 1)
  return None


def analyze_emit_spectrum(
    wavelengths_nm: Sequence[float] | np.ndarray,
    reflectance: Sequence[float] | np.ndarray,
    good_wavelengths: Sequence[int] | np.ndarray,
    mineral_system: str,
    jpl_group1_mineral: str = 'None',
    jpl_group1_depth: float = 0.0,
    jpl_group2_mineral: str = 'None',
    jpl_group2_depth: float = 0.0,
    granule_id: str = '',
    acquisition_date: str = '',
    overpasses_checked: int = 1,
    local_veg_reflectance: Sequence[float] | np.ndarray | None = None,
) -> EmitVerificationResult:
  """Computes 285-band continuum-removed depths and deterministic Gate 6 verdict."""
  wl = np.asarray(wavelengths_nm, dtype=np.float64)
  rfl = np.asarray(reflectance, dtype=np.float64)
  good = np.asarray(good_wavelengths, dtype=np.int32)

  valid = (good == 1) & np.isfinite(rfl) & (rfl > 0.002) & (rfl < 1.2)
  clean_wl = wl[valid]
  clean_rfl = rfl[valid]

  def _band_at(target_nm: float) -> float:
    if clean_wl.size == 0:
      return float('nan')
    return float(clean_rfl[int(np.argmin(np.abs(clean_wl - target_nm)))])

  r_560, r_665, r_865, r_1610 = (
      _band_at(560.0),
      _band_at(665.0),
      _band_at(865.0),
      _band_at(1610.0),
  )
  ndsi = (
      float((r_560 - r_1610) / max(r_560 + r_1610, 1e-6))
      if math.isfinite(r_560) and math.isfinite(r_1610)
      else 1.0
  )
  ndvi = (
      float((r_865 - r_665) / max(r_865 + r_665, 1e-6))
      if math.isfinite(r_865) and math.isfinite(r_665)
      else 1.0
  )

  veg_fraction_unmixed = 0.0
  rock_rfl = rfl
  if local_veg_reflectance is not None and ndsi <= 0.25 and 0.22 < ndvi <= 0.55:
    rock_rfl, veg_fraction_unmixed = unmix_partial_vegetation(
        wl, rfl, good, np.asarray(local_veg_reflectance, dtype=np.float64)
    )

  valid_rock = (
      (good == 1)
      & np.isfinite(rock_rfl)
      & (rock_rfl > 0.002)
      & (rock_rfl < 1.2)
  )
  clean_wl = wl[valid_rock]
  clean_rfl = rock_rfl[valid_rock]

  swir_cont_sel = (clean_wl >= 1550.0) & (clean_wl <= 2250.0)
  vnir_cont_sel = (clean_wl >= 700.0) & (clean_wl <= 1050.0)
  swir_continuum = (
      float(np.median(clean_rfl[swir_cont_sel]))
      if int(np.sum(swir_cont_sel)) >= 5
      else 0.0
  )
  vnir_continuum = (
      float(np.median(clean_rfl[vnir_cont_sel]))
      if int(np.sum(vnir_cont_sel)) >= 5
      else 0.0
  )
  is_shadow = (
      swir_continuum < MIN_SUNLIT_SWIR_CONTINUUM
      or vnir_continuum < MIN_SUNLIT_VNIR_CONTINUUM
  )

  def _swir_bd(t_nm: float, l_nm: float, r_nm: float) -> float:
    return spectral.continuum_removed_band_depth(
        clean_wl,
        clean_rfl,
        t_nm,
        l_nm,
        r_nm,
        min_continuum=MIN_SUNLIT_SWIR_CONTINUUM,
        min_abs_drop=MIN_ABS_REFLECTANCE_DROP,
    )

  bd_fe = spectral.continuum_removed_band_depth(
      clean_wl,
      clean_rfl,
      880.0,
      760.0,
      1060.0,
      min_continuum=MIN_SUNLIT_VNIR_CONTINUUM,
      min_abs_drop=MIN_ABS_REFLECTANCE_DROP,
  )
  bd_arg = _swir_bd(2165.0, 2110.0, 2230.0)
  bd_aloh = _swir_bd(2200.0, 2120.0, 2260.0)
  bd_boh = _swir_bd(2250.0, 2210.0, 2300.0)
  bd_carb = _swir_bd(2335.0, 2275.0, 2390.0)
  bd_mag = _swir_bd(2300.0, 2240.0, 2365.0)
  bd_talc = _swir_bd(2315.0, 2250.0, 2375.0)
  bd_dol = _swir_bd(2320.0, 2250.0, 2380.0)
  bd_gyp = _swir_bd(1750.0, 1680.0, 1810.0)

  if is_shadow:
    swir_min_nm = carb_min_nm = fe_min_nm = None
  else:
    swir_min_nm = _find_window_min_nm(
        clean_wl,
        clean_rfl,
        2120.0,
        2390.0,
        2110.0,
        2400.0,
        MIN_SUNLIT_SWIR_CONTINUUM,
        0.015,
        5,
    )
    carb_min_nm = _find_window_min_nm(
        clean_wl,
        clean_rfl,
        2280.0,
        2360.0,
        2245.0,
        2395.0,
        MIN_SUNLIT_SWIR_CONTINUUM,
        0.020,
        4,
    )
    fe_min_nm = _find_window_min_nm(
        clean_wl,
        clean_rfl,
        820.0,
        960.0,
        750.0,
        1060.0,
        MIN_SUNLIT_VNIR_CONTINUUM,
        0.020,
        4,
    )

  g1_clean = jpl_group1_mineral or 'None'
  g2_clean = jpl_group2_mineral or 'None'
  g2_is_carb = _contains_any(
      g2_clean, _CARBONATE_KEYWORDS
  ) and not _contains_any(g2_clean, _PEGMATITE_MICA_KEYWORDS)
  g2_is_peg_mica = _contains_any(g2_clean, _PEGMATITE_MICA_KEYWORDS)
  g1_is_hydro = _contains_any(g1_clean, _HYDROTHERMAL_G1_KEYWORDS)
  g2_is_hydro = _contains_any(g2_clean, _HYDROTHERMAL_G2_KEYWORDS)
  g2_is_mg_ind = _contains_any(g2_clean, _MG_INDUSTRIAL_G2_KEYWORDS)
  g1_is_iron = _contains_any(g1_clean, _STRATIFORM_IRON_G1_KEYWORDS)

  veg_blocked = (ndvi > 0.22) and (veg_fraction_unmixed <= 0.0)
  is_snow_or_veg = (ndsi > 0.25) or veg_blocked or (clean_wl.size < 100)
  if is_snow_or_veg:
    status = 'WARN'
    rationale = (
        'Available EMIT overpass had snow/closed-canopy cover '
        f'(NDSI={ndsi:.2f}, NDVI={ndvi:.2f}); awaiting clearer pass.'
    )
  elif is_shadow:
    status = 'WARN'
    rationale = (
        'EMIT overpass pixel is in topographic shadow (VNIR'
        f' cont={vnir_continuum:.3f}, SWIR cont={swir_continuum:.3f} < sunlit'
        ' floor'
        f' {MIN_SUNLIT_VNIR_CONTINUUM:.3f}/{MIN_SUNLIT_SWIR_CONTINUUM:.3f});'
        ' diffuse skylight and low SNR invalidate relative band depths and'
        ' Tetracorder IDs — awaiting sunlit pass.'
    )
  elif mineral_system == 'mg_carbonate_talc':
    mg_depth = max(bd_mag, bd_talc, bd_dol)
    any_carb_or_gyp = max(mg_depth, bd_carb, bd_gyp)
    mg_shifted = (
        carb_min_nm is not None and carb_min_nm <= 2328.0 and mg_depth >= 0.035
    )
    gypsum_hit = bd_gyp >= 0.030 or (
        'gypsum' in g2_clean.lower() and jpl_group2_depth >= 0.03
    )
    if (g2_is_mg_ind and jpl_group2_depth >= 0.03) or mg_shifted or gypsum_hit:
      status = 'PASS'
      if gypsum_hit:
        mineral_lbl = 'Gypsum evaporite (1750 nm)'
      elif carb_min_nm is not None and carb_min_nm <= 2308.0:
        mineral_lbl = f'Magnesite ({carb_min_nm:.0f} nm)'
      elif carb_min_nm is not None and carb_min_nm <= 2318.0:
        mineral_lbl = f'Talc / Mg-OH ({carb_min_nm:.0f} nm)'
      else:
        mineral_lbl = f'High-Mg Dolomite ({carb_min_nm or 2320:.0f} nm)'
      rationale = (
          f'EMIT 285-band confirms industrial {mineral_lbl}'
          f' (Mg2300={bd_mag:.3f}, Talc2315={bd_talc:.3f},'
          f' Dol2320={bd_dol:.3f}, Gyp1750={bd_gyp:.3f}; JPL Group-2:'
          f' {g2_clean}).'
      )
    elif bd_carb >= 0.035 or ('calcite' in g2_clean.lower()):
      status = 'WARN'
      rationale = (
          'EMIT 285-band indicates ordinary Calcite limestone'
          f' (min={carb_min_nm or 2335:.0f} nm, CO3={bd_carb:.3f}; JPL Group-2:'
          f' {g2_clean}) rather than higher-value'
          ' Magnesite/Talc/Dolomite/Gypsum.'
      )
    elif any_carb_or_gyp < 0.025:
      status = 'REJECT'
      rationale = (
          'EMIT 285-band lacks Mg-carbonate, talc, dolomite, or gypsum'
          f' absorption (max depth={any_carb_or_gyp:.3f}; JPL Group-2:'
          f' {g2_clean}).'
      )
    else:
      status = 'WARN'
      rationale = (
          f'Modest 60m EMIT Mg-carbonate/talc signal (Mg2300={bd_mag:.3f}, '
          f'Dol2320={bd_dol:.3f}, CO3={bd_carb:.3f}; JPL Group-2: {g2_clean}).'
      )
  elif mineral_system == 'stratiform_iron':
    pure_carb_false = bd_carb >= 0.10 and bd_fe < 0.025 and not g1_is_iron
    if pure_carb_false or (bd_fe < 0.015 and not g1_is_iron):
      status = 'REJECT'
      rationale = (
          'EMIT 285-band lacks diagnostic 860-930 nm Fe3+ iron-oxide'
          f' crystal-field absorption (Fe880={bd_fe:.3f}; JPL G1={g1_clean},'
          f' G2={g2_clean}).'
      )
    elif bd_fe >= 0.045 or (
        g1_is_iron and jpl_group1_depth >= 0.045 and bd_fe >= 0.025
    ):
      status = 'PASS'
      fe_species = (
          'Hematite'
          if (fe_min_nm is not None and fe_min_nm <= 890.0)
          else 'Goethite / Limonite'
      )
      rationale = (
          f'EMIT 285-band confirms strong {fe_species} iron-oxide crystal-field'
          f' absorption (Fe880={bd_fe:.3f}, min={fe_min_nm or 880:.0f} nm; JPL'
          f' G1={g1_clean} depth={jpl_group1_depth:.2f}).'
      )
    else:
      status = 'WARN'
      rationale = (
          'Moderate iron-oxide absorption in 60m EMIT pixel'
          f' (Fe880={bd_fe:.3f}, JPL G1={g1_clean}'
          f' depth={jpl_group1_depth:.2f}) — verify ironstone bed thickness and'
          ' grade in field.'
      )
  elif mineral_system == 'pegmatite_leucogranite':
    peg_depth = max(bd_aloh, bd_boh)
    carb_dominant = (bd_carb >= 0.045 and bd_carb > peg_depth + 0.020) or (
        g2_is_carb and bd_carb > peg_depth + 0.010
    )
    if carb_dominant:
      status = 'REJECT'
      rationale = (
          'EMIT 285-band confirms carbonate/limestone host '
          f'(2335 nm CO3 depth={bd_carb:.3f} > Al-OH={bd_aloh:.3f}; '
          f'JPL Group-2: {g2_clean}).'
      )
    elif (peg_depth >= 0.030 and bd_aloh + bd_boh >= bd_carb) or (
        g2_is_peg_mica and jpl_group2_depth >= 0.03
    ):
      status = 'PASS'
      rationale = (
          'EMIT 285-band confirms Al-OH/B-OH felsic pegmatite/mica absorption'
          f' (2200nm={bd_aloh:.3f}, 2250nm={bd_boh:.3f}; JPL Group-2:'
          f' {g2_clean}).'
      )
    else:
      status = 'WARN'
      rationale = (
          'Weak SWIR mica/tourmaline absorption in 60m EMIT pixel '
          f'(2200nm={bd_aloh:.3f}, 2250nm={bd_boh:.3f}; possible quartz-albite '
          f'leucogranite or sub-pixel dyke; JPL Group-2: {g2_clean}).'
      )
  else:
    clay_depth = max(bd_arg, bd_aloh, bd_boh)
    pure_carb = (
        (g2_is_carb or bd_carb >= 0.080)
        and not g1_is_hydro
        and bd_fe < 0.025
        and clay_depth < 0.025
        and bd_carb >= 0.045
    )
    if pure_carb:
      status = 'REJECT'
      rationale = (
          'EMIT 285-band shows unaltered carbonate rock without iron-oxide or '
          f'hydrothermal clay absorption (JPL Group-2: {g2_clean}).'
      )
    elif (
        bd_fe >= 0.040
        or clay_depth >= 0.035
        or (g1_is_hydro and jpl_group1_depth >= 0.04)
        or (g2_is_hydro and jpl_group2_depth >= 0.04)
    ):
      status = 'PASS'
      rationale = (
          'EMIT 285-band confirms hydrothermal alteration '
          f'(Fe880={bd_fe:.3f}, Clay2165/2200={max(bd_arg, bd_aloh):.3f}; '
          f'JPL G1={g1_clean}, G2={g2_clean}).'
      )
    else:
      status = 'WARN'
      rationale = (
          f'Modest 60m EMIT alteration depth (Fe880={bd_fe:.3f}, '
          f'Clay={clay_depth:.3f}; JPL G1={g1_clean}, G2={g2_clean}) — '
          'outcrop may be narrower than EMIT 60m pixel.'
      )

  unmix_tag = (
      f' [unmixed f_veg={veg_fraction_unmixed:.2f}]'
      if veg_fraction_unmixed > 0.0
      else ''
  )
  shadow_tag = ' [SHADOW]' if is_shadow else ''
  measured = (
      f'VNIR={vnir_continuum:.3f}, SWIR={swir_continuum:.3f}{shadow_tag}, '
      f'Fe880={bd_fe:.3f}, AlOH2200={bd_aloh:.3f}, BOH2250={bd_boh:.3f}, '
      f'CO3_2335={bd_carb:.3f}{unmix_tag} | JPL G1={g1_clean} '
      f'({jpl_group1_depth:.2f}), G2={g2_clean} ({jpl_group2_depth:.2f})'
  )
  verdict = GateVerdict(
      gate_id='G6_EMIT_285BAND_HYPERSPECTRAL',
      title='NASA EMIT 285-Band & JPL Tetracorder',
      status=status,
      measured=measured,
      threshold=(
          'EMIT sunlit narrow-band mineral depth >= 0.03 & '
          'consistent JPL Tetracorder match'
      ),
      rationale=rationale,
  )

  rfl_clean_out: list[float | None] = [
      round(float(r_val), 4)
      if g_flag == 1
      and math.isfinite(float(r_val))
      and -0.05 < float(r_val) < 1.5
      else None
      for r_val, g_flag in zip(rock_rfl, good, strict=True)
  ]

  return EmitVerificationResult(
      granule_id=granule_id,
      acquisition_date=acquisition_date,
      wavelengths_nm=tuple(round(float(w), 1) for w in wl),
      reflectance=tuple(rfl_clean_out),
      good_wavelengths=tuple(int(g) for g in good),
      ndsi=round(ndsi, 3),
      ndvi=round(ndvi, 3),
      bd_fe_880=round(bd_fe, 4),
      bd_argillic_2165=round(bd_arg, 4),
      bd_aloh_2200=round(bd_aloh, 4),
      bd_boh_feoh_2250=round(bd_boh, 4),
      bd_carbonate_2335=round(bd_carb, 4),
      swir_min_nm=swir_min_nm,
      jpl_group1_mineral=g1_clean,
      jpl_group1_depth=round(float(jpl_group1_depth), 4),
      jpl_group2_mineral=g2_clean,
      jpl_group2_depth=round(float(jpl_group2_depth), 4),
      gate_verdict=verdict,
      overpasses_checked=overpasses_checked,
      veg_fraction_unmixed=round(veg_fraction_unmixed, 3),
      bd_magnesite_2300=round(bd_mag, 4),
      bd_talc_2315=round(bd_talc, 4),
      bd_dolomite_2320=round(bd_dol, 4),
      bd_gypsum_1750=round(bd_gyp, 4),
      carb_min_nm=carb_min_nm,
      fe_min_nm=fe_min_nm,
      swir_continuum=round(swir_continuum, 4),
      vnir_continuum=round(vnir_continuum, 4),
      is_shadow=is_shadow,
  )
