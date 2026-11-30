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

"""Deterministic 5-gate and 6-gate physical falsification verifiers."""

from collections.abc import Sequence
import math
from typing import Any

from mineral_discovery.physics import spectral
from mineral_discovery.physics.terrain import TerrainMetrics
from mineral_discovery.pipeline.models import GateVerdict
import numpy as np


def robust_mad_z(values: np.ndarray, background: np.ndarray) -> float:
  """Computes robust median/MAD z-score contrast of foreground over background."""
  bg = background[np.isfinite(background)]
  fg = values[np.isfinite(values)]
  if bg.size < 10 or fg.size == 0:
    return 0.0
  med = float(np.median(bg))
  mad = float(np.median(np.abs(bg - med))) * 1.4826
  scale = mad if mad > 1e-6 else max(float(np.std(bg)), 1e-6)
  return float((float(np.median(fg)) - med) / scale)


def evaluate_five_falsification_gates(
    mineral_system: str,
    cluster_mask: np.ndarray,
    bg_mask: np.ndarray,
    score_map: np.ndarray,
    prospect: spectral.ProspectivityResult,
    terrain: TerrainMetrics,
    s2_post: spectral.Sentinel2Stack,
    s2_pre: spectral.Sentinel2Stack | None,
    aster: spectral.AsterStack | None,
    fine_pixel_size_m: float,
    best_usgs_sam_deg: float,
    fine_max_ndvi: float = 0.18,
) -> tuple[tuple[GateVerdict, ...], float, float]:
  """Evaluates all 5 deterministic physical falsification gates on a target."""
  # Gate 1: Illumination & Topographic Shadow / Cliff Rejection
  med_slope = float(np.nanmedian(terrain.slope_deg[cluster_mask]))
  min_cos_i = float(np.nanmedian(prospect.cos_incidence_min[cluster_mask]))
  if med_slope <= 48.0 and min_cos_i >= 0.25:
    g1_status = 'PASS'
    g1_note = 'Well-illuminated outcrop free of steep gorge shadow artifacts.'
  elif med_slope <= 55.0 and min_cos_i >= 0.18:
    g1_status = 'WARN'
    g1_note = 'Moderately steep terrain; verify topographic shading in field.'
  else:
    g1_status = 'REJECT'
    g1_note = (
        'Extreme slope or shadow incidence causes numerical band-ratio blowup.'
    )
  gate1 = GateVerdict(
      gate_id='G1_ILLUMINATION_SLOPE',
      title='Topographic Shadow & Slope',
      status=g1_status,
      measured=f'slope={med_slope:.1f} deg, cos(i)={min_cos_i:.2f}',
      threshold='slope <= 48 deg & cos(i) >= 0.25',
      rationale=g1_note,
  )

  # Gate 2: Multi-Epoch Dry-Season Persistence
  if s2_pre is not None:

    def _track_diagnostic_z(stack: spectral.Sentinel2Stack) -> float:
      valid_s2 = (
          np.isfinite(stack.blue)
          & np.isfinite(stack.red)
          & np.isfinite(stack.nir08)
          & np.isfinite(stack.swir16)
          & np.isfinite(stack.swir22)
          & (stack.blue > 0.005)
          & (stack.nir08 > 0.005)
          & (stack.swir22 > 0.005)
      )
      fg_m = cluster_mask & valid_s2
      bg_m = bg_mask & valid_s2
      if int(np.sum(fg_m)) < 2 or int(np.sum(bg_m)) < 10:
        return float('nan')
      aloh = stack.swir16 / np.maximum(stack.swir22, 0.005)
      ferric = stack.red / np.maximum(stack.blue, 0.005)
      gossan = stack.swir16 / np.maximum(stack.nir08, 0.005)
      if mineral_system in ('pegmatite_leucogranite', 'mg_carbonate_talc'):
        albedo = 0.25 * (stack.blue + stack.green + stack.red + stack.nir08)
        felsic = albedo / np.maximum(np.sqrt(np.maximum(ferric, 0.01)), 0.1)
        return max(
            robust_mad_z(aloh[fg_m], aloh[bg_m]),
            robust_mad_z(felsic[fg_m], felsic[bg_m]),
        )
      if mineral_system == 'stratiform_iron':
        iron_cf = (0.5 * stack.red + 0.5 * stack.swir16) / np.maximum(
            stack.nir08, 0.005
        )
        return max(
            robust_mad_z(ferric[fg_m], ferric[bg_m]),
            robust_mad_z(iron_cf[fg_m], iron_cf[bg_m]),
        )
      return max(
          robust_mad_z(ferric[fg_m], ferric[bg_m]),
          robust_mad_z(gossan[fg_m], gossan[bg_m]),
          robust_mad_z(aloh[fg_m], aloh[bg_m]),
      )

    z_epoch1 = _track_diagnostic_z(s2_post)
    z_epoch2 = _track_diagnostic_z(s2_pre)
    epoch2_mask, _ = spectral.build_bare_rock_mask(
        s2_pre, terrain, max_ndvi=fine_max_ndvi
    )
    epoch2_bare_frac = float(np.mean(epoch2_mask[cluster_mask]))

    if epoch2_bare_frac < 0.25 or not math.isfinite(z_epoch2):
      g2_status = 'WARN'
      g2_note = (
          'Outcrop occluded by snow/cloud in second epoch; cannot confirm '
          'or falsify multi-year persistence.'
      )
    elif min(z_epoch1, z_epoch2) >= 1.2:
      g2_status = 'PASS'
      g2_note = (
          'Spectral anomaly persists cleanly across independent satellite '
          'years.'
      )
    elif min(z_epoch1, z_epoch2) >= 0.6:
      g2_status = 'WARN'
      g2_note = (
          'Moderate attenuation between satellite epochs; inspect'
          ' snow/moisture.'
      )
    else:
      g2_status = 'REJECT'
      g2_note = (
          'Exposed bare rock in both epochs, but anomaly vanished in Epoch 2 '
          '(transient mudflow/moisture/artifact).'
      )
    z1_str = f'{z_epoch1:.2f}' if math.isfinite(z_epoch1) else 'nan'
    z2_str = f'{z_epoch2:.2f}' if math.isfinite(z_epoch2) else 'nan'
    g2_measured = (
        f'z_epoch1={z1_str}, z_epoch2={z2_str}, '
        f'epoch2_bare={epoch2_bare_frac * 100:.0f}%'
    )
  else:
    g2_status = 'WARN'
    g2_measured = 'single dry-season epoch only'
    g2_note = 'Awaiting second independent epoch for persistence confirmation.'
  gate2 = GateVerdict(
      gate_id='G2_MULTISEASON_PERSISTENCE',
      title='Multi-Epoch Bedrock Persistence',
      status=g2_status,
      measured=g2_measured,
      threshold='min(z_epoch1, z_epoch2) >= 1.2 when bare in both epochs',
      rationale=g2_note,
  )

  # Gate 3: Cross-Sensor Agreement (Sentinel-2 <-> ASTER SWIR/TIR)
  raw = prospect.raw_indices
  has_aster_swir = (
      aster is not None
      and 'aster_rbd6_aloh_muscovite' in raw
      and np.any(np.isfinite(raw['aster_rbd6_aloh_muscovite'][cluster_mask]))
  )
  has_aster_tir = (
      aster is not None
      and 'aster_qi_quartz' in raw
      and np.any(np.isfinite(raw['aster_qi_quartz'][cluster_mask]))
  )
  if has_aster_swir:
    rbd5 = float(np.nanmedian(raw['aster_rbd5_argillic'][cluster_mask]))
    rbd6 = float(np.nanmedian(raw['aster_rbd6_aloh_muscovite'][cluster_mask]))
    rbd7 = float(np.nanmedian(raw['aster_rbd7_boh_tourmaline'][cluster_mask]))
    rbd8 = float(np.nanmedian(raw['aster_rbd8_carbonate'][cluster_mask]))
    qi_val = (
        float(np.nanmedian(raw['aster_qi_quartz'][cluster_mask]))
        if has_aster_tir
        else float('nan')
    )
    ci_val = (
        float(np.nanmedian(raw['aster_ci_carbonate'][cluster_mask]))
        if has_aster_tir
        else float('nan')
    )
    if mineral_system == 'pegmatite_leucogranite':
      peg_peak = max(rbd6, rbd7)
      if rbd8 > 1.07 and rbd8 > peg_peak + 0.04:
        g3_status = 'REJECT'
        g3_note = (
            'ASTER 2336 nm CO3 absorption dominates Al-OH/B-OH: carbonate '
            'limestone/dolomite cliff masquerading as bright leucogranite.'
        )
      elif peg_peak >= 1.02 and (not has_aster_tir or qi_val >= 0.99):
        g3_status = 'PASS'
        g3_note = (
            'ASTER SWIR Al-OH/B-OH and TIR Quartz Index agree with felsic '
            'pegmatite/leucogranite mineralogy.'
        )
      else:
        g3_status = 'WARN'
        g3_note = 'Weak ASTER SWIR/TIR felsic contrast; check EMIT 285-band.'
    elif mineral_system == 'mg_carbonate_talc':
      if (
          rbd8 < 1.005
          or rbd6 > rbd8 + 0.04
          or (has_aster_tir and qi_val > 1.06 and rbd8 < 1.02)
      ):
        g3_status = 'REJECT'
        g3_note = (
            'ASTER SWIR/TIR indicates siliceous quartzite or Al-OH clay '
            'pelite rather than industrial Mg-carbonate/talc/dolomite.'
        )
      elif rbd8 >= 1.03 and (
          rbd8 >= rbd6 or (has_aster_tir and ci_val >= 1.015)
      ):
        g3_status = 'PASS'
        g3_note = (
            'ASTER SWIR 2336 nm CO3/Mg-OH and TIR Carbonate Index confirm '
            'carbonate/Mg-silicate bedrock; confirm Mg species via EMIT.'
        )
      else:
        g3_status = 'WARN'
        g3_note = 'Modest ASTER carbonate/Mg-OH contrast; verify with EMIT.'
    elif mineral_system == 'stratiform_iron':
      if rbd8 > 1.09:
        g3_status = 'REJECT'
        g3_note = (
            'ASTER SWIR shows strong carbonate cliff rather than dense '
            'stratiform hematite/goethite ironstone.'
        )
      elif rbd8 <= 1.05:
        g3_status = 'PASS'
        g3_note = (
            'ASTER SWIR rules out carbonate host; consistent with dense '
            'iron-oxide ironstone (verify 860-930 nm Fe3+ via EMIT).'
        )
      else:
        g3_status = 'WARN'
        g3_note = 'Mixed carbonate-ironstone SWIR response; check EMIT.'
    else:
      hydro_peak = max(rbd5, rbd6, rbd7)
      if hydro_peak >= 1.03 and rbd8 < hydro_peak + 0.05:
        g3_status = 'PASS'
        g3_note = (
            'ASTER SWIR argillic/phyllic/Fe-OH absorption confirms '
            'hydrothermal alteration halo.'
        )
      elif rbd8 > 1.09 and hydro_peak < 1.01:
        g3_status = 'REJECT'
        g3_note = (
            'ASTER SWIR shows pure carbonate host rock without clay/Fe-OH '
            'hydrothermal absorption.'
        )
      else:
        g3_status = 'WARN'
        g3_note = 'Modest ASTER SWIR clay contrast; confirm with EMIT.'
    g3_measured = (
        f'RBD5={rbd5:.3f}, RBD6={rbd6:.3f}, RBD7={rbd7:.3f}, '
        f'RBD8(CO3)={rbd8:.3f}'
        + (f', QI={qi_val:.3f}, CI={ci_val:.3f}' if has_aster_tir else '')
    )
  else:
    g3_status = 'WARN'
    g3_note = (
        'No cloud-free pre-2008 ASTER SWIR swath over pixel; Sentinel-2 '
        'matches USGS reference cleanly (awaiting EMIT confirmation).'
        if best_usgs_sam_deg <= 10.0
        else 'No ASTER SWIR coverage and broad Sentinel-2 SAM angle.'
    )
    g3_measured = f'no ASTER SWIR; S2 USGS SAM={best_usgs_sam_deg:.1f} deg'
  gate3 = GateVerdict(
      gate_id='G3_CROSS_SENSOR_SPECTRAL',
      title='Cross-Sensor ASTER/S2 Mineral Agreement',
      status=g3_status,
      measured=g3_measured,
      threshold='ASTER SWIR & TIR indices consistent with target mineral track',
      rationale=g3_note,
  )

  # Gate 4: Bedrock Outcrop vs. Alluvial Valley-Floor Gravel
  med_tpi = float(np.nanmedian(terrain.tpi_m[cluster_mask]))
  if med_slope < 4.5 and med_tpi < -12.0:
    g4_status = 'REJECT'
    g4_note = (
        'Flat valley floor (negative TPI, low slope): likely transported '
        'alluvial gravel/riverbed rather than in-situ bedrock.'
    )
  elif med_slope < 8.0 and med_tpi < -8.0:
    g4_status = 'WARN'
    g4_note = 'Lower valley apron / colluvial fan; verify in-situ outcrop.'
  else:
    g4_status = 'PASS'
    g4_note = (
        'Coherent hillslope/ridge geomorphic position consistent with bedrock.'
    )
  gate4 = GateVerdict(
      gate_id='G4_BEDROCK_VS_ALLUVIAL',
      title='Bedrock vs. Alluvial Gravel',
      status=g4_status,
      measured=f'TPI={med_tpi:+.1f} m, slope={med_slope:.1f} deg',
      threshold='not flat valley bottom (slope >= 4.5 deg or TPI >= -12 m)',
      rationale=g4_note,
  )

  # Gate 5: Outcrop Spatial Coherence & Local MAD Contrast SNR
  n_px = int(np.sum(cluster_mask))
  area_m2 = float(n_px) * fine_pixel_size_m * fine_pixel_size_m
  mad_z = robust_mad_z(score_map[cluster_mask], score_map[bg_mask])
  if n_px >= 4 and mad_z >= 2.0:
    g5_status = 'PASS'
    g5_note = 'Spatially coherent outcrop with strong contrast over local rock.'
  elif n_px >= 2 and mad_z >= 1.4:
    g5_status = 'WARN'
    g5_note = 'Small or moderate-contrast outcrop near detection floor.'
  else:
    g5_status = 'REJECT'
    g5_note = 'Isolated pixel noise or insufficient contrast over background.'
  gate5 = GateVerdict(
      gate_id='G5_COHERENCE_SNR',
      title='Outcrop Spatial Coherence & SNR',
      status=g5_status,
      measured=f'pixels={n_px} ({area_m2:.0f} m^2), MAD z={mad_z:.2f}',
      threshold='>= 4 pixels (>= 1,600 m^2) & MAD z >= 2.0',
      rationale=g5_note,
  )

  return (gate1, gate2, gate3, gate4, gate5), mad_z, area_m2


def classify_verdict(gates: Sequence[GateVerdict]) -> str:
  """Combines deterministic gate verdicts into a final target status."""
  if any(g.status == 'REJECT' for g in gates):
    return 'FALSIFIED_REJECTED'
  pass_count = sum(1 for g in gates if g.status == 'PASS')
  if pass_count >= 4:
    return 'VERIFIED_CANDIDATE'
  return 'PROVISIONAL_TARGET'


def reclassify_six_gates(gates: Sequence[dict[str, Any]]) -> str:
  """Combines serialized 6-gate verdict dicts into a final target status."""
  if any(g['status'] == 'REJECT' for g in gates):
    return 'FALSIFIED_REJECTED'
  pass_count = sum(1 for g in gates if g['status'] == 'PASS')
  if pass_count >= 4:
    return 'VERIFIED_CANDIDATE'
  return 'PROVISIONAL_TARGET'
