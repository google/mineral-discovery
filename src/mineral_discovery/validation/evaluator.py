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

"""Strictly read-only blind ground-truth evaluator over frozen scan outputs."""

from collections.abc import Sequence
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from mineral_discovery.geo import boundaries
from mineral_discovery.geo import grid
from mineral_discovery.validation import metrics
import numpy as np


@dataclasses.dataclass(frozen=True)
class GroundTruthLocality:
  """A published mineral occurrence loaded from a ground-truth JSON catalog."""

  locality_id: str
  name: str
  district: str
  suite: str
  expected_region_id: str
  lat: float
  lon: float
  mineral_system: str
  deposit_style: str
  commodities: str
  source: str


def load_ground_truth_json(
    json_path: str | Path,
) -> tuple[GroundTruthLocality, ...]:
  """Loads published ground-truth mineral localities from a JSON file."""
  with Path(json_path).open('r', encoding='utf-8') as f:
    raw = json.load(f)
  items = raw.get('localities', raw) if isinstance(raw, dict) else raw
  return tuple(
      GroundTruthLocality(
          locality_id=str(item['locality_id']),
          name=str(item['name']),
          district=str(item.get('district', '')),
          suite=str(item.get('suite', 'default')),
          expected_region_id=str(item['expected_region_id']),
          lat=float(item['lat']),
          lon=float(item['lon']),
          mineral_system=str(item['mineral_system']),
          deposit_style=str(item.get('deposit_style', 'hard_rock')),
          commodities=str(item.get('commodities', '')),
          source=str(item.get('source', '')),
      )
      for item in items
  )


@dataclasses.dataclass(frozen=True)
class LocalityEvaluation:
  """Blind evaluation metrics for a single ground-truth locality."""

  locality_id: str
  name: str
  district: str
  region_id: str
  mineral_system: str
  deposit_style: str
  lat: float
  lon: float
  in_frozen_bbox: bool
  inside_region: bool | None
  conservation_status: str
  bare_frac_500m: float
  bare_frac_1km: float
  bare_frac_2km: float
  bare_pixels_1km: int
  bare_pixels_2km: int
  track_max_1km: float | None
  track_p90_1km: float | None
  track_max_2km: float | None
  track_p90_2km: float | None
  any_track_max_2km: float | None
  matched_disc_pct_1km: float | None
  matched_disc_pct_2km: float | None
  matched_disc_p90_pct_2km: float | None
  uncond_disc_pct_2km: float | None
  nearest_surviving_target_id: str
  nearest_surviving_km: float | None
  nearest_any_target_id: str
  nearest_any_km: float | None


@dataclasses.dataclass(frozen=True)
class BlindBenchmarkSummary:
  """Aggregated unbiased blind validation metrics over a frozen scan."""

  suite: str
  output_dir: str
  total_localities_in_suite: int
  in_bbox_total: int
  in_bbox_hard_rock: int
  in_bbox_placer: int
  out_of_bbox_ids: tuple[str, ...]
  observable_hard_rock_500m: int
  observable_hard_rock_1km: int
  observable_hard_rock_2km: int
  observable_all_2km: int
  pixel_roc_auc_hard_rock_1km: float | None
  pixel_roc_auc_hard_rock_2km: float | None
  pixel_roc_auc_all_2km: float | None
  matched_disc_roc_auc_hard_rock_2km: float | None
  median_matched_disc_pct_hard_rock_2km: float | None
  mean_matched_disc_pct_hard_rock_2km: float | None
  lift_at_top10_hard_rock_2km: float | None
  lift_at_top20_hard_rock_2km: float | None
  surviving_within_10km_hard_rock: int
  surviving_within_5km_hard_rock: int
  localities: tuple[LocalityEvaluation, ...]


def evaluate_frozen_scan(
    output_dir: str,
    localities: Sequence[GroundTruthLocality],
    suite: str | None = None,
    boundary_index: boundaries.RegionBoundaryIndex | None = None,
    n_null_discs: int = 500,
    seed: int = 42,
    score_mode: str = 'auto',
) -> BlindBenchmarkSummary:
  """Evaluates a frozen scan directory blindly against published localities."""
  report_path = os.path.join(output_dir, 'discovery_report.json')
  with open(report_path, encoding='utf-8') as f:
    report = json.load(f)

  suite_label = suite or 'all'
  suite_locs = (
      [loc for loc in localities if loc.suite == suite]
      if suite and suite != 'all'
      else list(localities)
  )
  targets = report.get('targets', [])
  surviving_targets = [
      t for t in targets if t.get('verdict') != 'FALSIFIED_REJECTED'
  ]

  rasters: dict[str, dict[str, Any]] = {}
  for reg in report.get('regions', []):
    rid = str(reg['region_id'])
    npz_path = os.path.join(output_dir, str(reg['raster_npz_relpath']))
    if not os.path.isfile(npz_path):
      continue
    data = np.load(npz_path)
    bbox_arr = data['bbox']
    has_sar = 'sar_structural_score' in data and 'observable_mask' in data
    mode = (
        ('fused' if has_sar else 'optical')
        if score_mode == 'auto'
        else score_mode
    )
    if mode == 'sar_only' and has_sar:
      sar_s = np.asarray(data['sar_structural_score'], dtype=np.float64)
      peg = hyd = mgc = fe = sar_s
      bare = np.asarray(data['sar_valid_mask'], dtype=np.uint8) > 0
    elif mode == 'optical' and 'optical_pegmatite_score' in data:
      peg = np.asarray(data['optical_pegmatite_score'], dtype=np.float64)
      hyd = np.asarray(data['optical_hydrothermal_score'], dtype=np.float64)
      mgc = (
          np.asarray(data['optical_mg_carbonate_score'], dtype=np.float64)
          if 'optical_mg_carbonate_score' in data
          else (
              np.asarray(data['mg_carbonate_score'], dtype=np.float64)
              if 'mg_carbonate_score' in data
              else peg
          )
      )
      fe = (
          np.asarray(data['optical_stratiform_iron_score'], dtype=np.float64)
          if 'optical_stratiform_iron_score' in data
          else (
              np.asarray(data['stratiform_iron_score'], dtype=np.float64)
              if 'stratiform_iron_score' in data
              else hyd
          )
      )
      bare = np.asarray(data['bare_rock_mask'], dtype=np.uint8) > 0
    elif mode == 'fused' and has_sar:
      peg = np.asarray(data['pegmatite_score'], dtype=np.float64)
      hyd = np.asarray(data['hydrothermal_score'], dtype=np.float64)
      mgc = (
          np.asarray(data['mg_carbonate_score'], dtype=np.float64)
          if 'mg_carbonate_score' in data
          else peg
      )
      fe = (
          np.asarray(data['stratiform_iron_score'], dtype=np.float64)
          if 'stratiform_iron_score' in data
          else hyd
      )
      bare = np.asarray(data['observable_mask'], dtype=np.uint8) > 0
    else:
      peg = np.asarray(data['pegmatite_score'], dtype=np.float64)
      hyd = np.asarray(data['hydrothermal_score'], dtype=np.float64)
      mgc = (
          np.asarray(data['mg_carbonate_score'], dtype=np.float64)
          if 'mg_carbonate_score' in data
          else peg
      )
      fe = (
          np.asarray(data['stratiform_iron_score'], dtype=np.float64)
          if 'stratiform_iron_score' in data
          else hyd
      )
      bare = np.asarray(data['bare_rock_mask'], dtype=np.uint8) > 0

    valid_region = (
        np.isfinite(peg) | np.isfinite(hyd) | np.isfinite(mgc) | np.isfinite(fe)
    )
    lon_grid, lat_grid, pixel_m = metrics.raster_lon_lat_grids(
        bbox_arr, peg.shape
    )
    rasters[rid] = {
        'bbox': grid.GeoBBox(*[float(x) for x in bbox_arr]),
        'peg': peg,
        'hyd': hyd,
        'mgc': mgc,
        'fe': fe,
        'bare': bare,
        'valid_region': valid_region,
        'lon_grid': lon_grid,
        'lat_grid': lat_grid,
        'pixel_m': pixel_m,
    }

  def _track_map(rinfo: dict[str, Any], track: str) -> np.ndarray:
    if track == 'pegmatite_leucogranite':
      return rinfo['peg']
    if track == 'mg_carbonate_talc':
      return rinfo['mgc']
    if track == 'stratiform_iron':
      return rinfo['fe']
    return rinfo['hyd']

  rng = np.random.default_rng(seed)
  null_cache: dict[
      tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]
  ] = {}

  def _get_null(
      rid: str, track: str, radius_km: float
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (rid, track, radius_km)
    if key not in null_cache:
      rinfo = rasters[rid]
      smap = _track_map(rinfo, track)
      rad_px = (radius_km * 1000.0) / max(rinfo['pixel_m'], 1.0)
      null_cache[key] = metrics.sample_matched_disc_distribution(
          smap,
          rinfo['bare'],
          rinfo['valid_region'],
          radius_px=rad_px,
          rng=rng,
          n_samples=n_null_discs,
      )
    return null_cache[key]

  pos_norm_hr_1km: list[np.ndarray] = []
  neg_norm_hr_1km: list[np.ndarray] = []
  pos_norm_hr_2km: list[np.ndarray] = []
  neg_norm_hr_2km: list[np.ndarray] = []
  pos_norm_all_2km: list[np.ndarray] = []
  neg_norm_all_2km: list[np.ndarray] = []
  sorted_bg_cache: dict[tuple[str, str], np.ndarray] = {}

  def _to_region_pct(rid: str, track: str, vals: np.ndarray) -> np.ndarray:
    key = (rid, track)
    if key not in sorted_bg_cache:
      rinfo = rasters[rid]
      bg = _track_map(rinfo, track)[rinfo['bare']]
      sorted_bg_cache[key] = np.sort(bg[np.isfinite(bg)])
    bg = sorted_bg_cache[key]
    if bg.size == 0:
      return np.array([], dtype=np.float64)
    return np.searchsorted(bg, vals, side='right') / float(bg.size)

  near_any_loc_masks: dict[tuple[str, str], np.ndarray] = {}
  evals: list[LocalityEvaluation] = []
  out_of_bbox_ids: list[str] = []

  for loc in suite_locs:
    rid = loc.expected_region_id
    rinfo = rasters.get(rid)
    in_bbox = bool(
        rinfo is not None and rinfo['bbox'].contains(loc.lon, loc.lat)
    )

    if boundary_index is not None:
      cls = boundary_index.classify_point(loc.lon, loc.lat)
      inside_reg: bool | None = cls.inside_region
      pa_status = (
          f"{cls.conservation_status} ({', '.join(cls.protected_areas)})"
          if cls.is_conservation_area
          else (
              f'NON_CONSERVATION ({cls.nearest_protected_area_km:.1f} km from'
              f' {cls.nearest_protected_area_name})'
              if cls.nearest_protected_area_name
              else 'NON_CONSERVATION'
          )
      )
    else:
      inside_reg = None
      pa_status = 'UNKNOWN'

    def _nearest_target(
        tlist: Sequence[dict[str, Any]],
    ) -> tuple[str, float | None]:
      best_id, best_km = '', float('inf')
      for t in tlist:
        d = grid.haversine_km(
            loc.lon, loc.lat, float(t['lon']), float(t['lat'])
        )
        if d < best_km:
          best_km, best_id = d, str(t['target_id'])
      return (best_id, round(best_km, 2)) if best_id else ('', None)

    near_surv_id, near_surv_km = _nearest_target(surviving_targets)
    near_any_id, near_any_km = _nearest_target(targets)

    if not in_bbox or rinfo is None:
      out_of_bbox_ids.append(loc.locality_id)
      evals.append(
          LocalityEvaluation(
              locality_id=loc.locality_id,
              name=loc.name,
              district=loc.district,
              region_id=rid,
              mineral_system=loc.mineral_system,
              deposit_style=loc.deposit_style,
              lat=loc.lat,
              lon=loc.lon,
              in_frozen_bbox=False,
              inside_region=inside_reg,
              conservation_status=pa_status,
              bare_frac_500m=0.0,
              bare_frac_1km=0.0,
              bare_frac_2km=0.0,
              bare_pixels_1km=0,
              bare_pixels_2km=0,
              track_max_1km=None,
              track_p90_1km=None,
              track_max_2km=None,
              track_p90_2km=None,
              any_track_max_2km=None,
              matched_disc_pct_1km=None,
              matched_disc_pct_2km=None,
              matched_disc_p90_pct_2km=None,
              uncond_disc_pct_2km=None,
              nearest_surviving_target_id=near_surv_id,
              nearest_surviving_km=near_surv_km,
              nearest_any_target_id=near_any_id,
              nearest_any_km=near_any_km,
          )
      )
      continue

    dist_km = metrics.geodesic_km_grid(
        rinfo['lon_grid'], rinfo['lat_grid'], loc.lon, loc.lat
    )
    valid_region = rinfo['valid_region']
    bare = rinfo['bare']
    smap = _track_map(rinfo, loc.mineral_system)
    any_map = np.fmax(
        np.fmax(rinfo['peg'], rinfo['hyd']),
        np.fmax(rinfo['mgc'], rinfo['fe']),
    )

    def _window_stats(
        rad_km: float,
    ) -> tuple[float, int, float | None, float | None, np.ndarray]:
      win_valid = valid_region & (dist_km <= rad_km)
      win_bare = bare & (dist_km <= rad_km)
      denom = max(int(np.sum(win_valid)), 1)
      n_bare = int(np.sum(win_bare))
      frac = float(n_bare) / denom
      if n_bare == 0:
        return frac, 0, None, None, np.array([], dtype=np.float64)
      vals = smap[win_bare]
      vals = vals[np.isfinite(vals)]
      if vals.size == 0:
        return frac, 0, None, None, np.array([], dtype=np.float64)
      return (
          frac,
          int(vals.size),
          round(float(np.max(vals)), 4),
          round(float(np.percentile(vals, 90.0)), 4),
          vals,
      )

    bf_500, _, _, _, _ = _window_stats(0.5)
    bf_1k, np_1k, max_1k, p90_1k, vals_1k = _window_stats(1.0)
    bf_2k, np_2k, max_2k, p90_2k, vals_2k = _window_stats(2.0)

    any_vals_2k = any_map[bare & (dist_km <= 2.0)]
    any_vals_2k = any_vals_2k[np.isfinite(any_vals_2k)]
    any_max_2k = (
        round(float(np.max(any_vals_2k)), 4) if any_vals_2k.size > 0 else None
    )

    obs_max_1k, _, _ = _get_null(rid, loc.mineral_system, 1.0)
    obs_max_2k, obs_p90_2k, uncond_max_2k = _get_null(
        rid, loc.mineral_system, 2.0
    )

    pct_1k = (
        round(float(np.mean(obs_max_1k <= max_1k)) * 100.0, 1)
        if (max_1k is not None and obs_max_1k.size > 0)
        else None
    )
    pct_2k = (
        round(float(np.mean(obs_max_2k <= max_2k)) * 100.0, 1)
        if (max_2k is not None and obs_max_2k.size > 0)
        else None
    )
    p90_pct_2k = (
        round(float(np.mean(obs_p90_2k <= p90_2k)) * 100.0, 1)
        if (p90_2k is not None and obs_p90_2k.size > 0)
        else None
    )
    uncond_pct_2k = (
        round(
            float(
                np.mean(
                    uncond_max_2k <= (max_2k if max_2k is not None else 0.0)
                )
            )
            * 100.0,
            1,
        )
        if uncond_max_2k.size > 0
        else None
    )

    key_rt = (rid, loc.mineral_system)
    if key_rt not in near_any_loc_masks:
      near_any_loc_masks[key_rt] = np.zeros_like(bare, dtype=bool)
    near_any_loc_masks[key_rt] |= dist_km <= 5.0

    if vals_2k.size > 0:
      pos_norm_all_2km.append(_to_region_pct(rid, loc.mineral_system, vals_2k))
      if loc.deposit_style == 'hard_rock':
        pos_norm_hr_2km.append(_to_region_pct(rid, loc.mineral_system, vals_2k))
    if vals_1k.size > 0 and loc.deposit_style == 'hard_rock':
      pos_norm_hr_1km.append(_to_region_pct(rid, loc.mineral_system, vals_1k))

    evals.append(
        LocalityEvaluation(
            locality_id=loc.locality_id,
            name=loc.name,
            district=loc.district,
            region_id=rid,
            mineral_system=loc.mineral_system,
            deposit_style=loc.deposit_style,
            lat=loc.lat,
            lon=loc.lon,
            in_frozen_bbox=True,
            inside_region=inside_reg,
            conservation_status=pa_status,
            bare_frac_500m=round(bf_500, 4),
            bare_frac_1km=round(bf_1k, 4),
            bare_frac_2km=round(bf_2k, 4),
            bare_pixels_1km=np_1k,
            bare_pixels_2km=np_2k,
            track_max_1km=max_1k,
            track_p90_1km=p90_1k,
            track_max_2km=max_2k,
            track_p90_2km=p90_2k,
            any_track_max_2km=any_max_2k,
            matched_disc_pct_1km=pct_1k,
            matched_disc_pct_2km=pct_2k,
            matched_disc_p90_pct_2km=p90_pct_2k,
            uncond_disc_pct_2km=uncond_pct_2k,
            nearest_surviving_target_id=near_surv_id,
            nearest_surviving_km=near_surv_km,
            nearest_any_target_id=near_any_id,
            nearest_any_km=near_any_km,
        )
    )

  for (rid, track), excl_mask in near_any_loc_masks.items():
    rinfo = rasters[rid]
    neg_vals = _track_map(rinfo, track)[rinfo['bare'] & ~excl_mask]
    neg_vals = neg_vals[np.isfinite(neg_vals)]
    if neg_vals.size > 0:
      norm_neg = _to_region_pct(rid, track, neg_vals)
      neg_norm_all_2km.append(norm_neg)
      neg_norm_hr_2km.append(norm_neg)
      neg_norm_hr_1km.append(norm_neg)

  def _pooled_auc(
      pos_list: Sequence[np.ndarray], neg_list: Sequence[np.ndarray]
  ) -> float | None:
    if not pos_list or not neg_list:
      return None
    auc = metrics.mann_whitney_roc_auc(
        np.concatenate(pos_list), np.concatenate(neg_list)
    )
    return round(auc, 4) if auc is not None else None

  in_box_evals = [e for e in evals if e.in_frozen_bbox]
  hr_evals = [e for e in in_box_evals if e.deposit_style == 'hard_rock']
  pl_evals = [e for e in in_box_evals if e.deposit_style == 'placer']
  obs_hr_pcts_2k = [
      e.matched_disc_pct_2km
      for e in hr_evals
      if e.matched_disc_pct_2km is not None
  ]

  return BlindBenchmarkSummary(
      suite=suite_label,
      output_dir=output_dir,
      total_localities_in_suite=len(suite_locs),
      in_bbox_total=len(in_box_evals),
      in_bbox_hard_rock=len(hr_evals),
      in_bbox_placer=len(pl_evals),
      out_of_bbox_ids=tuple(out_of_bbox_ids),
      observable_hard_rock_500m=sum(
          1 for e in hr_evals if e.bare_frac_500m > 0
      ),
      observable_hard_rock_1km=sum(
          1 for e in hr_evals if e.bare_pixels_1km > 0
      ),
      observable_hard_rock_2km=sum(
          1 for e in hr_evals if e.bare_pixels_2km > 0
      ),
      observable_all_2km=sum(1 for e in in_box_evals if e.bare_pixels_2km > 0),
      pixel_roc_auc_hard_rock_1km=_pooled_auc(pos_norm_hr_1km, neg_norm_hr_1km),
      pixel_roc_auc_hard_rock_2km=_pooled_auc(pos_norm_hr_2km, neg_norm_hr_2km),
      pixel_roc_auc_all_2km=_pooled_auc(pos_norm_all_2km, neg_norm_all_2km),
      matched_disc_roc_auc_hard_rock_2km=(
          round(float(np.mean(obs_hr_pcts_2k)) / 100.0, 4)
          if obs_hr_pcts_2k
          else None
      ),
      median_matched_disc_pct_hard_rock_2km=(
          round(float(np.median(obs_hr_pcts_2k)), 1) if obs_hr_pcts_2k else None
      ),
      mean_matched_disc_pct_hard_rock_2km=(
          round(float(np.mean(obs_hr_pcts_2k)), 1) if obs_hr_pcts_2k else None
      ),
      lift_at_top10_hard_rock_2km=(
          round(float(np.mean([p >= 90.0 for p in obs_hr_pcts_2k])) / 0.10, 2)
          if obs_hr_pcts_2k
          else None
      ),
      lift_at_top20_hard_rock_2km=(
          round(float(np.mean([p >= 80.0 for p in obs_hr_pcts_2k])) / 0.20, 2)
          if obs_hr_pcts_2k
          else None
      ),
      surviving_within_10km_hard_rock=sum(
          1
          for e in hr_evals
          if e.nearest_surviving_km is not None
          and e.nearest_surviving_km <= 10.0
      ),
      surviving_within_5km_hard_rock=sum(
          1
          for e in hr_evals
          if e.nearest_surviving_km is not None
          and e.nearest_surviving_km <= 5.0
      ),
      localities=tuple(evals),
  )


def format_blind_validation_markdown(summary: BlindBenchmarkSummary) -> str:
  """Renders a clean Markdown blind ground-truth validation report."""
  lines = [
      f'# Strictly Blind Ground-Truth Validation Report ({summary.suite})',
      '',
      f'Evaluated Frozen Scan: `{summary.output_dir}`',
      '',
      '## Aggregate Blind Validation Metrics',
      '',
      '| Metric | Value |',
      '| :--- | :--- |',
      (
          f'| In-Box Ground-Truth Localities | **{summary.in_bbox_total}**'
          f' ({summary.in_bbox_hard_rock} hard-rock, {summary.in_bbox_placer}'
          f' alluvial placer; out-of-bbox: {len(summary.out_of_bbox_ids)}) |'
      ),
      (
          '| Observability (Hard-Rock, ≤500m / ≤1km / ≤2km) |'
          f' **{summary.observable_hard_rock_500m}/{summary.in_bbox_hard_rock}**'
          f' / **{summary.observable_hard_rock_1km}/{summary.in_bbox_hard_rock}**'
          f' / **{summary.observable_hard_rock_2km}/{summary.in_bbox_hard_rock}** |'
      ),
      (
          '| Unbiased Pixel-Level ROC-AUC (Hard-Rock ≤1km / ≤2km) |'
          f' **{summary.pixel_roc_auc_hard_rock_1km}** /'
          f' **{summary.pixel_roc_auc_hard_rock_2km}** |'
      ),
      (
          '| Unbiased Pixel-Level ROC-AUC (All In-Box ≤2km) |'
          f' **{summary.pixel_roc_auc_all_2km}** |'
      ),
      (
          '| Matched-2km-Disc Peak ROC-AUC (Observable Hard-Rock) |'
          f' **{summary.matched_disc_roc_auc_hard_rock_2km}** |'
      ),
      (
          '| Matched-2km-Disc Median / Mean Percentile (Observable Hard-Rock) |'
          f' **{summary.median_matched_disc_pct_hard_rock_2km}%** /'
          f' **{summary.mean_matched_disc_pct_hard_rock_2km}%** |'
      ),
      (
          '| Lift@Top-10% / Lift@Top-20% (Observable Hard-Rock, 2km Disc) |'
          f' **{summary.lift_at_top10_hard_rock_2km}x** /'
          f' **{summary.lift_at_top20_hard_rock_2km}x** |'
      ),
      (
          '| Surviving Targets Within 5km / 10km of Hard-Rock Localities |'
          f' **{summary.surviving_within_5km_hard_rock}/{summary.in_bbox_hard_rock}**'
          f' / **{summary.surviving_within_10km_hard_rock}/{summary.in_bbox_hard_rock}** |'
      ),
      '',
      '## Per-Locality Blind Audit',
      '',
      (
          '| Locality | Admin Unit | Track | Style | In-Box | Bare% (1km / 2km)'
          ' | Track Max (2km) | Matched-2km Disc Pct | Nearest Surviving Target'
          ' (km) | Conservation Status |'
      ),
      (
          '| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | :--- |'
          ' :--- |'
      ),
  ]
  track_labels = {
      'pegmatite_leucogranite': 'Pegmatite',
      'hydrothermal_alteration': 'Hydrothermal',
      'mg_carbonate_talc': 'Mg-Carb/Talc',
      'stratiform_iron': 'Stratiform Fe',
  }
  for e in summary.localities:
    track_lbl = track_labels.get(e.mineral_system, e.mineral_system)
    bare_str = (
        f'{e.bare_frac_1km*100:.1f}% / {e.bare_frac_2km*100:.1f}%'
        if e.in_frozen_bbox
        else 'OUT-OF-BOX'
    )
    max_str = (
        f'{e.track_max_2km:.3f}'
        if e.track_max_2km is not None
        else 'Occluded (0 px)'
    )
    pct_str = (
        f'{e.matched_disc_pct_2km:.1f}%'
        if e.matched_disc_pct_2km is not None
        else '—'
    )
    near_str = (
        f'{e.nearest_surviving_target_id} ({e.nearest_surviving_km:.1f} km)'
        if e.nearest_surviving_km is not None
        else '—'
    )
    lines.append(
        f'| {e.name} | {e.district} | {track_lbl} | {e.deposit_style} | '
        f"{'YES' if e.in_frozen_bbox else 'NO'} | {bare_str} | {max_str} | "
        f'{pct_str} | {near_str} | {e.conservation_status} |'
    )
  return '\n'.join(lines) + '\n'
