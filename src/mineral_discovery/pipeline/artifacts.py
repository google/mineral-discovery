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

"""Artifact serialization: thumbnails, RFC 8259 JSON, GeoJSON, and Markdown."""

from collections.abc import Sequence
import dataclasses
import datetime
import json
import math
import os
from typing import Any

from mineral_discovery.config.loader import region_metadata_dict
from mineral_discovery.config.schema import RegionConfig
from mineral_discovery.physics.endmembers import USGS_ENDMEMBERS
from mineral_discovery.pipeline.models import CandidateTarget
from mineral_discovery.pipeline.models import RegionScanSummary
import numpy as np
from PIL import Image
from scipy import ndimage


def sanitize_json(obj: Any) -> Any:
  """Recursively converts NaN/Inf floats to None for strict RFC 8259 JSON."""
  if isinstance(obj, float):
    return obj if math.isfinite(obj) else None
  if isinstance(obj, dict):
    return {k: sanitize_json(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [sanitize_json(v) for v in obj]
  return obj


def render_rgb_crop(
    r_band: np.ndarray,
    g_band: np.ndarray,
    b_band: np.ndarray,
    cluster_mask: np.ndarray,
    out_path: str,
) -> None:
  """Renders a contrast-stretched 3-band PNG with anomaly outline."""
  channels = []
  for band in (r_band, g_band, b_band):
    finite = band[np.isfinite(band)]
    if finite.size < 4:
      lo, hi = 0.0, 1.0
    else:
      lo = float(np.percentile(finite, 2.0))
      hi = float(np.percentile(finite, 98.0))
      if hi - lo < 1e-4:
        hi = lo + 1e-4
    norm = np.clip((np.nan_to_num(band, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    channels.append((norm * 255.0).astype(np.uint8))
  rgb = np.stack(channels, axis=-1)

  outline = ndimage.binary_dilation(cluster_mask, iterations=1) & ~cluster_mask
  rgb[outline] = np.array([56, 224, 255], dtype=np.uint8)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  Image.fromarray(rgb, mode='RGB').save(out_path)


def write_discovery_outputs(
    output_dir: str,
    regions: Sequence[RegionScanSummary],
    targets: Sequence[CandidateTarget],
    region_config: RegionConfig | None = None,
) -> None:
  """Exports discovery_report.json, targets.geojson, and summary.md."""
  generated_at = datetime.datetime.now(datetime.timezone.utc).strftime(
      '%Y-%m-%dT%H:%M:%SZ'
  )
  target_dicts = [sanitize_json(dataclasses.asdict(t)) for t in targets]
  report_payload: dict[str, Any] = {
      'generated_at_utc': generated_at,
      'data_license': (
          '100% Open Public Data: Sentinel-2 L2A (Copernicus Open), '
          'Copernicus DEM GLO-30 (Open), ASTER L1T (NASA/METI Open), '
          'NASA EMIT L2A/L2B (NASA Open Science), USGS Spectral Library v7 '
          '(Public Domain).'
      ),
      'regions': [dataclasses.asdict(r) for r in regions],
      'targets': target_dicts,
      'usgs_endmembers': {
          k: dataclasses.asdict(v) for k, v in USGS_ENDMEMBERS.items()
      },
  }
  if region_config is not None:
    report_payload['region_metadata'] = region_metadata_dict(region_config)

  report = sanitize_json(report_payload)
  with open(
      os.path.join(output_dir, 'discovery_report.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(report, f, indent=2, allow_nan=False)

  features = [
      {
          'type': 'Feature',
          'geometry': {
              'type': 'Point',
              'coordinates': [t.lon, t.lat, t.elevation_m],
          },
          'properties': t_dict,
      }
      for t, t_dict in zip(targets, target_dicts, strict=True)
  ]
  geojson = sanitize_json({'type': 'FeatureCollection', 'features': features})
  with open(
      os.path.join(output_dir, 'targets.geojson'), 'w', encoding='utf-8'
  ) as f:
    json.dump(geojson, f, indent=2, allow_nan=False)

  title = (
      region_config.name
      if region_config is not None
      else 'Mineral Discovery Loop'
  )
  lines = [
      f'# {title} — Discovery Report',
      '',
      (
          f'Generated: `{generated_at}` | Inputs: 100% Open Public Satellite'
          ' Data (Sentinel-2 L2A, Copernicus DEM GLO-30, ASTER SWIR/TIR, NASA'
          ' EMIT CMR).'
      ),
      '',
      '## Corridor Summary',
      '',
      (
          '| Corridor | Admin Unit | Area (km²) | Bare Rock % | Verified | '
          'Provisional | Falsified (Caught) |'
      ),
      '| :--- | :--- | ---: | ---: | ---: | ---: | ---: |',
  ]
  for reg in regions:
    lines.append(
        f'| {reg.name} | {reg.province} | {reg.area_km2:,.0f} | '
        f'{reg.bare_rock_fraction * 100:.1f}% | {reg.verified_count} | '
        f'{reg.provisional_count} | {reg.falsified_count} |'
    )
  lines.extend([
      '',
      '## Top Surviving Mineral Target Candidates',
      '',
      (
          '| Target ID | Verdict | System | Lon, Lat | Elev (m) | Score | '
          'MAD z | USGS Match (SAM°) | Nearest Road | Protected Area | EMIT |'
      ),
      (
          '| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |'
          ' :--- | ---: |'
      ),
  ])
  sys_labels = {
      'pegmatite_leucogranite': 'Pegmatite/Leuco',
      'hydrothermal_alteration': 'Hydrothermal',
      'mg_carbonate_talc': 'Mg-Carb/Talc',
      'stratiform_iron': 'Stratiform Iron',
  }
  for target in targets:
    if target.verdict == 'FALSIFIED_REJECTED':
      continue
    pa_str = (
        f"YES ({', '.join(target.economic_context.protected_areas)})"
        if target.economic_context.is_conservation_area
        else 'NO (Open)'
    )
    lines.append(
        f'| {target.target_id} | **{target.verdict}** | '
        f'{sys_labels.get(target.mineral_system, target.mineral_system)} | '
        f'`{target.lon:.4f}, {target.lat:.4f}` | {target.elevation_m:.0f} | '
        f'{target.fine_score:.3f} | {target.mad_z_score:.2f} | '
        f'{target.best_usgs_match} ({target.best_usgs_sam_deg:.1f}°) | '
        f'{target.economic_context.nearest_road_km:.1f} km '
        f'({target.economic_context.nearest_road_name}) | {pa_str} | '
        f'{len(target.emit_granules)} |'
    )

  falsified = [t for t in targets if t.verdict == 'FALSIFIED_REJECTED']
  if falsified:
    lines.extend([
        '',
        '## Falsified False Positives Caught by 5-Gate Verifier',
        '',
        '| Target ID | System | Lon, Lat | Rejection Gate(s) | Reason |',
        '| :--- | :--- | :--- | :--- | :--- |',
    ])
    for target in falsified:
      bad = [g for g in target.gates if g.status == 'REJECT']
      gate_ids = ', '.join(g.gate_id for g in bad)
      reason = '; '.join(g.rationale for g in bad)
      lines.append(
          f'| {target.target_id} | {target.mineral_system} | '
          f'`{target.lon:.4f}, {target.lat:.4f}` | `{gate_ids}` | {reason} |'
      )

  with open(os.path.join(output_dir, 'summary.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')


def write_emit_summary_md(
    output_dir: str,
    report: dict[str, Any],
    stats: dict[str, int],
) -> None:
  """Writes an updated 6-gate summary markdown report including EMIT findings."""
  meta = report.get('region_metadata') or {}
  title = str(meta.get('name') or 'Mineral Discovery Loop')
  lines = [
      f'# {title} — 6-Gate NASA EMIT Report',
      '',
      (
          f"EMIT Verified: `{report.get('emit_verified_at_utc', '')}` | "
          f"Gate 6 Outcomes: **{stats['emit_pass']} PASS**, "
          f"**{stats['emit_warn']} WARN**, **{stats['emit_reject']} REJECT**, "
          f"**{stats['emit_missing']} no-overpass** | "
          f"Promoted to Verified: **+{stats['promoted_to_verified']}**, "
          f"Demoted to Falsified: **-{stats['demoted_to_falsified']}**."
      ),
      '',
      '## Corridor Summary (Post-EMIT 6-Gate)',
      '',
      '| Corridor | Admin Unit | Verified | Provisional | Falsified (Caught) |',
      '| :--- | :--- | ---: | ---: | ---: |',
  ]
  for reg in report['regions']:
    lines.append(
        f"| {reg['name']} | {reg['province']} | {reg['verified_count']} | "
        f"{reg['provisional_count']} | {reg['falsified_count']} |"
    )

  lines.extend([
      '',
      '## Surviving Targets (Live NASA EMIT 285-Band & Conservation Status)',
      '',
      (
          '| Target ID | Verdict | Conservation / Park | System | Coords | Elev'
          ' | Score | Gate 6 | JPL G1 (Fe-Oxide) | JPL G2 (Clay/Mica/Carb) |'
          ' Al-OH 2200 | Fe 880 | CO3 2335 | Road |'
      ),
      (
          '| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |'
          ' :--- | ---: | ---: | ---: | :--- |'
      ),
  ])
  sys_labels = {
      'pegmatite_leucogranite': 'Pegmatite',
      'hydrothermal_alteration': 'Hydrothermal',
      'mg_carbonate_talc': 'Mg-Carb/Talc',
      'stratiform_iron': 'Stratiform Fe',
  }
  for t in report['targets']:
    if t['verdict'] == 'FALSIFIED_REJECTED':
      continue
    ev = t.get('emit_verification') or {}
    g6 = next(
        (
            g
            for g in t['gates']
            if g['gate_id'] == 'G6_EMIT_285BAND_HYPERSPECTRAL'
        ),
        None,
    )
    g6_st = g6['status'] if g6 else 'N/A'
    ec = t.get('economic_context') or {}
    pa_names = ec.get('protected_areas') or []
    is_ca = bool(ec.get('is_conservation_area', bool(pa_names)))
    ca_lbl = f"**YES** ({', '.join(pa_names)})" if is_ca else 'NO (Open)'
    lines.append(
        f"| {t['target_id']} | **{t['verdict']}** | {ca_lbl} | "
        f"{sys_labels.get(t['mineral_system'], t['mineral_system'])} | "
        f"`{t['lat']:.4f}, {t['lon']:.4f}` | {t['elevation_m']:.0f}m | "
        f"{t['fine_score']:.3f} | **{g6_st}** | "
        f"{ev.get('jpl_group1_mineral', '—')} | "
        f"{ev.get('jpl_group2_mineral', '—')} | "
        f"{ev.get('bd_aloh_2200', 0.0):.3f} | "
        f"{ev.get('bd_fe_880', 0.0):.3f} | "
        f"{ev.get('bd_carbonate_2335', 0.0):.3f} | "
        f"{ec.get('nearest_road_km', 0.0):.1f} km |"
    )

  falsified = [
      t for t in report['targets'] if t['verdict'] == 'FALSIFIED_REJECTED'
  ]
  if falsified:
    lines.extend([
        '',
        '## All Falsified False Positives (Including EMIT 285-Band Rejections)',
        '',
        '| Target ID | System | Coords | Rejection Gate(s) | Reason |',
        '| :--- | :--- | :--- | :--- | :--- |',
    ])
    for t in falsified:
      bad = [g for g in t['gates'] if g['status'] == 'REJECT']
      gids = ', '.join(g['gate_id'] for g in bad)
      reason = '; '.join(g['rationale'] for g in bad)
      lines.append(
          f"| {t['target_id']} | {t['mineral_system']} | "
          f"`{t['lat']:.4f}, {t['lon']:.4f}` | `{gids}` | {reason} |"
      )

  with open(os.path.join(output_dir, 'summary.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
