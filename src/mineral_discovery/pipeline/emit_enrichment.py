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

"""Pass-3 NASA EMIT 285-band + JPL Tetracorder Gate-6 report enrichment."""

from concurrent import futures
import dataclasses
import datetime
import json
import logging
import os
from typing import Any

from mineral_discovery.config.schema import SeasonSchedule
from mineral_discovery.emit import opendap
from mineral_discovery.emit import spectrum
from mineral_discovery.pipeline import artifacts
from mineral_discovery.pipeline import gates as gate_eval

logger = logging.getLogger(__name__)


def _is_existing_low_continuum(target: dict[str, Any]) -> bool:
  ev = target.get('emit_verification')
  if not ev:
    return False
  if ev.get('is_shadow'):
    return True
  wls = ev.get('wavelengths_nm') or []
  rfl = ev.get('reflectance') or []
  swir = sorted(
      float(r)
      for w, r in zip(wls, rfl)
      if r is not None and 1550.0 <= float(w) <= 2250.0
  )
  vnir = sorted(
      float(r)
      for w, r in zip(wls, rfl)
      if r is not None and 700.0 <= float(w) <= 1050.0
  )
  sw_med = swir[len(swir) // 2] if swir else 0.0
  vn_med = vnir[len(vnir) // 2] if vnir else 0.0
  return (
      sw_med < spectrum.MIN_SUNLIT_SWIR_CONTINUUM
      or vn_med < spectrum.MIN_SUNLIT_VNIR_CONTINUUM
  )


def run_emit_enrichment(
    output_dir: str,
    token_file: str = '',
    seasons: SeasonSchedule = SeasonSchedule(),
    max_workers: int = 4,
    include_falsified: bool = False,
    only_warn_or_missing: bool = False,
    only_shadow: bool = False,
) -> dict[str, int]:
  """Runs Gate-6 EMIT verification on targets in output_dir and re-exports."""
  report_path = os.path.join(output_dir, 'discovery_report.json')
  with open(report_path, encoding='utf-8') as f:
    report = json.load(f)

  token = opendap.load_earthdata_token(token_file)
  client = opendap.EmitOpendapClient(token, seasons=seasons)
  targets: list[dict[str, Any]] = report['targets']

  def _needs_verify(t: dict[str, Any]) -> bool:
    if not include_falsified and t['verdict'] == 'FALSIFIED_REJECTED':
      return False
    if only_shadow:
      return _is_existing_low_continuum(t)
    if not only_warn_or_missing:
      return True
    g6 = next(
        (
            g
            for g in t['gates']
            if g['gate_id'] == 'G6_EMIT_285BAND_HYPERSPECTRAL'
        ),
        None,
    )
    return g6 is None or g6['status'] == 'WARN'

  to_verify = [t for t in targets if _needs_verify(t)]
  logger.info(
      'Starting Gate-6 NASA EMIT 285-band verification on %d targets...',
      len(to_verify),
  )

  def _verify_one(
      target: dict[str, Any],
  ) -> tuple[str, spectrum.EmitVerificationResult | None]:
    res = client.verify_target(
        lon=float(target['lon']),
        lat=float(target['lat']),
        mineral_system=str(target['mineral_system']),
    )
    return str(target['target_id']), res

  results_by_id: dict[str, spectrum.EmitVerificationResult | None] = {}
  with futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    fut_map = {pool.submit(_verify_one, t): t for t in to_verify}
    done_cnt = 0
    for fut in futures.as_completed(fut_map):
      tid, res = fut.result()
      done_cnt += 1
      results_by_id[tid] = res
      if res is not None:
        logger.info(
            '[%d/%d] EMIT %s -> %s | G1=%s G2=%s | AlOH=%.3f Fe=%.3f CO3=%.3f',
            done_cnt,
            len(to_verify),
            tid,
            res.gate_verdict.status,
            res.jpl_group1_mineral,
            res.jpl_group2_mineral,
            res.bd_aloh_2200,
            res.bd_fe_880,
            res.bd_carbonate_2335,
        )
      else:
        logger.info(
            '[%d/%d] EMIT %s -> no intersecting granule pixels found.',
            done_cnt,
            len(to_verify),
            tid,
        )

  stats = {
      'emit_pass': 0,
      'emit_warn': 0,
      'emit_reject': 0,
      'emit_missing': 0,
      'promoted_to_verified': 0,
      'demoted_to_falsified': 0,
  }

  for target in targets:
    tid = str(target['target_id'])
    if tid not in results_by_id:
      g6_existing = next(
          (
              g
              for g in target['gates']
              if g['gate_id'] == 'G6_EMIT_285BAND_HYPERSPECTRAL'
          ),
          None,
      )
      if g6_existing is not None:
        st = g6_existing['status']
        if st == 'PASS':
          stats['emit_pass'] += 1
        elif st == 'WARN':
          stats['emit_warn'] += 1
        elif st == 'REJECT':
          stats['emit_reject'] += 1
      continue

    old_verdict = str(target['verdict'])
    gates = [
        g
        for g in target['gates']
        if g['gate_id'] != 'G6_EMIT_285BAND_HYPERSPECTRAL'
    ]
    res = results_by_id[tid]
    if res is None:
      stats['emit_missing'] += 1
      target['gates'] = gates
      continue

    gates.append(dataclasses.asdict(res.gate_verdict))
    target['gates'] = gates
    res_dict = dataclasses.asdict(res)
    res_dict.pop('gate_verdict', None)
    target['emit_verification'] = res_dict

    if res.gate_verdict.status == 'PASS':
      stats['emit_pass'] += 1
    elif res.gate_verdict.status == 'WARN':
      stats['emit_warn'] += 1
    else:
      stats['emit_reject'] += 1

    new_verdict = gate_eval.reclassify_six_gates(gates)
    target['verdict'] = new_verdict
    if (
        old_verdict == 'PROVISIONAL_TARGET'
        and new_verdict == 'VERIFIED_CANDIDATE'
    ):
      stats['promoted_to_verified'] += 1
    elif (
        old_verdict != 'FALSIFIED_REJECTED'
        and new_verdict == 'FALSIFIED_REJECTED'
    ):
      stats['demoted_to_falsified'] += 1

  verdict_order = {
      'VERIFIED_CANDIDATE': 0,
      'PROVISIONAL_TARGET': 1,
      'FALSIFIED_REJECTED': 2,
  }
  targets.sort(
      key=lambda t: (
          verdict_order.get(t['verdict'], 3),
          -float(t['fine_score']),
      )
  )
  for reg in report['regions']:
    rid = reg['region_id']
    reg_targets = [t for t in targets if t['region_id'] == rid]
    reg['verified_count'] = sum(
        1 for t in reg_targets if t['verdict'] == 'VERIFIED_CANDIDATE'
    )
    reg['provisional_count'] = sum(
        1 for t in reg_targets if t['verdict'] == 'PROVISIONAL_TARGET'
    )
    reg['falsified_count'] = sum(
        1 for t in reg_targets if t['verdict'] == 'FALSIFIED_REJECTED'
    )

  report['emit_verified_at_utc'] = datetime.datetime.now(
      datetime.timezone.utc
  ).strftime('%Y-%m-%dT%H:%M:%SZ')

  clean_report = artifacts.sanitize_json(report)
  with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(clean_report, f, indent=2, allow_nan=False)

  features = [
      {
          'type': 'Feature',
          'geometry': {
              'type': 'Point',
              'coordinates': [t['lon'], t['lat'], t['elevation_m']],
          },
          'properties': t,
      }
      for t in clean_report['targets']
  ]
  with open(
      os.path.join(output_dir, 'targets.geojson'), 'w', encoding='utf-8'
  ) as f:
    json.dump(
        {'type': 'FeatureCollection', 'features': features},
        f,
        indent=2,
        allow_nan=False,
    )

  artifacts.write_emit_summary_md(output_dir, clean_report, stats)
  return stats
