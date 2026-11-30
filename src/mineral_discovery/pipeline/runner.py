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

"""End-to-end 3-pass coarse-to-fine mineral discovery loop runner."""

from collections.abc import Sequence
import logging
import os

from mineral_discovery.config.loader import evaluate_economic_context
from mineral_discovery.config.schema import CorridorSpec
from mineral_discovery.config.schema import RegionConfig
from mineral_discovery.geo import boundaries
from mineral_discovery.geo import grid
from mineral_discovery.physics import sar as sar_physics
from mineral_discovery.physics import spectral
from mineral_discovery.physics import terrain as terrain_physics
from mineral_discovery.pipeline import artifacts
from mineral_discovery.pipeline import gates as gate_eval
from mineral_discovery.pipeline import models
from mineral_discovery.pipeline import seeding
from mineral_discovery.sensors.base import EmitGranuleRef
from mineral_discovery.sensors.base import SatelliteBackend
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def _select_track_score(
    prospect: spectral.ProspectivityResult, mineral_system: str
) -> np.ndarray:
  if mineral_system == 'pegmatite_leucogranite':
    return prospect.pegmatite_score
  if mineral_system == 'mg_carbonate_talc':
    return (
        prospect.mg_carbonate_score
        if prospect.mg_carbonate_score is not None
        else prospect.pegmatite_score
    )
  if mineral_system == 'stratiform_iron':
    return (
        prospect.stratiform_iron_score
        if prospect.stratiform_iron_score is not None
        else prospect.hydrothermal_score
    )
  return prospect.hydrothermal_score


def drill_down_candidate(
    backend: SatelliteBackend,
    corridor: CorridorSpec,
    seed: models.CoarseCandidate,
    target_id: str,
    config: models.DiscoveryConfig,
    output_dir: str,
    region_config: RegionConfig | None = None,
    boundary_index: boundaries.RegionBoundaryIndex | None = None,
) -> models.CandidateTarget | None:
  """Executes Pass-2 native-resolution drill-down and 5-gate falsification."""
  win_bbox = grid.bbox_around_point(
      seed.lon, seed.lat, half_width_km=config.drill_half_width_km
  )
  lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(
      win_bbox, config.fine_pixel_size_m
  )
  dem = backend.fetch_dem(win_bbox, config.fine_pixel_size_m)
  s2_post = backend.fetch_sentinel2_season(
      win_bbox, config.fine_pixel_size_m, 'primary'
  )
  s2_pre = backend.fetch_sentinel2_season(
      win_bbox, config.fine_pixel_size_m, 'secondary'
  )
  if s2_post is None and s2_pre is None:
    return None
  primary = s2_post if s2_post is not None else s2_pre
  secondary = s2_pre if s2_post is not None else None
  assert primary is not None

  aster = backend.fetch_aster_swir_tir(
      win_bbox, config.fine_pixel_size_m, max_scenes=2
  )
  terrain = terrain_physics.compute_terrain_metrics(
      dem, pixel_size_m=config.fine_pixel_size_m
  )
  prospect = spectral.compute_prospectivity(
      s2_primary=primary,
      terrain=terrain,
      s2_secondary=secondary,
      aster=aster,
      max_ndvi=config.fine_max_ndvi,
  )
  score_map = _select_track_score(prospect, seed.mineral_system)

  h, w = score_map.shape
  yy, xx = np.mgrid[0:h, 0:w]
  rad_px = max(4.0, 600.0 / config.fine_pixel_size_m)
  center_disc = ((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2) <= rad_px * rad_px
  fine_region_mask = (
      boundary_index.region_mask(lon_grid, lat_grid)
      if boundary_index is not None
      else np.ones((h, w), dtype=bool)
  )
  bare_inside = prospect.bare_rock_mask & fine_region_mask
  local_bare = bare_inside & center_disc

  if int(np.sum(local_bare)) < 4:
    if not config.enable_sar_fusion:
      return None
    cy, cx = h // 2, w // 2
    if not fine_region_mask[cy, cx]:
      return None
    disc_mask = center_disc & fine_region_mask
    med_elev = round(float(np.nanmedian(terrain.elevation_m[disc_mask])), 1)
    med_slope = round(float(np.nanmedian(terrain.slope_deg[disc_mask])), 1)
    med_tpi = round(float(np.nanmedian(terrain.tpi_m[disc_mask])), 1)
    refined_lon = round(float(seed.lon), 5)
    refined_lat = round(float(seed.lat), 5)
    if boundary_index is not None and not boundary_index.is_inside_region(
        refined_lon, refined_lat
    ):
      return None
    econ = evaluate_economic_context(
        refined_lon,
        refined_lat,
        region_config=region_config,
        boundary_index=boundary_index,
    )
    emit_refs_sar: tuple[EmitGranuleRef, ...] = (
        backend.query_nasa_emit_granules(refined_lon, refined_lat)
        if config.query_emit_cmr
        else ()
    )
    rgb_rel = f'thumbnails/{target_id}_rgb.png'
    swir_rel = f'thumbnails/{target_id}_swir.png'
    small_ring = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 25.0
    artifacts.render_rgb_crop(
        primary.red,
        primary.green,
        primary.blue,
        small_ring,
        os.path.join(output_dir, rgb_rel),
    )
    artifacts.render_rgb_crop(
        primary.swir22,
        primary.swir16,
        primary.nir08,
        small_ring,
        os.path.join(output_dir, swir_rel),
    )
    sar_gates = (
        models.GateVerdict(
            gate_id='G1_ILLUMINATION_SLOPE',
            title='Topographic Slope & Layover Check',
            status='PASS' if 5.0 <= med_slope <= 48.0 else 'WARN',
            measured=f'slope={med_slope:.1f} deg (sub-canopy SAR)',
            threshold='5 deg <= slope <= 48 deg',
            rationale=(
                'Hillslope geometry suitable for L+C SAR structural inversion.'
            ),
        ),
        models.GateVerdict(
            gate_id='G2_SUBCANOPY_SAR_STRUCTURE',
            title='Dual-Frequency L+C SAR Structural Trap',
            status='PASS' if seed.coarse_score >= 0.60 else 'WARN',
            measured=(
                f'fused_sar_score={seed.coarse_score:.3f},'
                f' area_px={seed.coarse_area_px}'
            ),
            threshold='fused_sar_score >= 0.60',
            rationale=(
                'Persistent sub-canopy L-band (23.6 cm) + C-band (5.6 cm) '
                'fault-intersection & bedrock-penetration anomaly beneath '
                'closed forest canopy.'
            ),
        ),
        models.GateVerdict(
            gate_id='G3_OPTICAL_CANOPY_OCCLUSION',
            title='Optical Surface Verification Status',
            status='WARN',
            measured=f'bare_rock_20m_px={int(np.sum(local_bare))}',
            threshold='>= 4 bare pixels at 20 m for optical chemistry',
            rationale=(
                'Closed forest canopy blocks optical SWIR/EMIT mineralogy even '
                'at 20 m; requires field stream-sediment/geophysics follow-up.'
            ),
        ),
    )
    return models.CandidateTarget(
        target_id=target_id,
        region_id=corridor.corridor_id,
        region_name=corridor.name,
        mineral_system=seed.mineral_system,
        verdict='PROVISIONAL_TARGET',
        lon=refined_lon,
        lat=refined_lat,
        fine_score=round(float(seed.coarse_score), 4),
        coarse_score=seed.coarse_score,
        elevation_m=med_elev,
        slope_deg=med_slope,
        tpi_m=med_tpi,
        outcrop_area_m2=round(
            float(seed.coarse_area_px) * (config.coarse_pixel_size_m**2), 0
        ),
        mad_z_score=0.0,
        best_usgs_match='subcanopy_sar_structural',
        best_usgs_sam_deg=90.0,
        s2_spectrum=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        aster_swir_spectrum=None,
        aster_tir_indices={},
        gates=sar_gates,
        economic_context=econ,
        emit_granules=emit_refs_sar,
        rgb_thumbnail_relpath=rgb_rel,
        swir_thumbnail_relpath=swir_rel,
        scenes_used={
            's2_primary': primary.scene_id,
            's2_secondary': secondary.scene_id if secondary else 'none',
            'aster': aster.scene_id if aster else 'none',
            'sar_mode': 'alos2_palsar2_lband+s1_rtc_cband',
        },
    )

  bg_vals = score_map[bare_inside]
  peak_idx = int(np.argmax(np.where(local_bare, score_map, -1.0)))
  peak_y, peak_x = divmod(peak_idx, w)
  peak_score = float(score_map[peak_y, peak_x])

  thresh = max(float(np.percentile(bg_vals, 90.0)), 0.85 * peak_score)
  hot = bare_inside & (score_map >= thresh)
  labeled, _ = ndimage.label(hot, structure=np.ones((3, 3)))
  peak_label = int(labeled[peak_y, peak_x])
  if peak_label > 0:
    cluster_mask = labeled == peak_label
  else:
    cluster_mask = np.zeros_like(hot, dtype=bool)
    cluster_mask[peak_y, peak_x] = True

  bg_mask = bare_inside & ~cluster_mask
  if int(np.sum(bg_mask)) < 10:
    bg_mask = bare_inside

  s2_spec_list: list[float] = []
  for band in (
      primary.blue,
      primary.green,
      primary.red,
      primary.nir08,
      primary.swir16,
      primary.swir22,
  ):
    b_slice = band[cluster_mask]
    b_fin = b_slice[np.isfinite(b_slice)]
    s2_spec_list.append(
        round(float(np.median(b_fin)), 4) if b_fin.size > 0 else 0.0
    )
  s2_spec = tuple(s2_spec_list)

  aster_swir_spec: tuple[float, ...] | None = None
  if aster is not None and aster.swir_reflectance is not None:
    vals: list[float] = []
    for b_idx in range(6):
      band_slice = aster.swir_reflectance[b_idx][cluster_mask]
      finite_slice = band_slice[np.isfinite(band_slice)]
      if finite_slice.size == 0:
        vals = []
        break
      vals.append(float(np.median(finite_slice)))
    if len(vals) == 6:
      aster_swir_spec = tuple(round(v, 4) for v in vals)

  aster_tir_idx: dict[str, float] = {}
  for tir_key in ('aster_qi_quartz', 'aster_ci_carbonate', 'aster_si_silica'):
    if tir_key in prospect.raw_indices:
      tir_slice = prospect.raw_indices[tir_key][cluster_mask]
      finite_tir = tir_slice[np.isfinite(tir_slice)]
      if finite_tir.size > 0:
        aster_tir_idx[tir_key] = round(float(np.median(finite_tir)), 4)

  best_usgs_id, best_sam_deg = spectral.match_best_usgs_endmember(
      s2_spec, aster_swir_spec
  )
  gates, mad_z, area_m2 = gate_eval.evaluate_five_falsification_gates(
      mineral_system=seed.mineral_system,
      cluster_mask=cluster_mask,
      bg_mask=bg_mask,
      score_map=score_map,
      prospect=prospect,
      terrain=terrain,
      s2_post=primary,
      s2_pre=secondary,
      aster=aster,
      fine_pixel_size_m=config.fine_pixel_size_m,
      best_usgs_sam_deg=best_sam_deg,
      fine_max_ndvi=config.fine_max_ndvi,
  )
  verdict = gate_eval.classify_verdict(gates)

  refined_lon = round(float(lon_grid[peak_y, peak_x]), 5)
  refined_lat = round(float(lat_grid[peak_y, peak_x]), 5)
  if boundary_index is not None and not boundary_index.is_inside_region(
      refined_lon, refined_lat
  ):
    return None
  econ = evaluate_economic_context(
      refined_lon,
      refined_lat,
      region_config=region_config,
      boundary_index=boundary_index,
  )

  emit_refs: tuple[EmitGranuleRef, ...] = (
      backend.query_nasa_emit_granules(refined_lon, refined_lat)
      if config.query_emit_cmr and verdict != 'FALSIFIED_REJECTED'
      else ()
  )

  rgb_rel = f'thumbnails/{target_id}_rgb.png'
  swir_rel = f'thumbnails/{target_id}_swir.png'
  artifacts.render_rgb_crop(
      primary.red,
      primary.green,
      primary.blue,
      cluster_mask,
      os.path.join(output_dir, rgb_rel),
  )
  artifacts.render_rgb_crop(
      primary.swir22,
      primary.swir16,
      primary.nir08,
      cluster_mask,
      os.path.join(output_dir, swir_rel),
  )

  return models.CandidateTarget(
      target_id=target_id,
      region_id=corridor.corridor_id,
      region_name=corridor.name,
      mineral_system=seed.mineral_system,
      verdict=verdict,
      lon=refined_lon,
      lat=refined_lat,
      fine_score=round(peak_score, 4),
      coarse_score=seed.coarse_score,
      elevation_m=round(
          float(np.nanmedian(terrain.elevation_m[cluster_mask])), 1
      ),
      slope_deg=round(float(np.nanmedian(terrain.slope_deg[cluster_mask])), 1),
      tpi_m=round(float(np.nanmedian(terrain.tpi_m[cluster_mask])), 1),
      outcrop_area_m2=round(area_m2, 0),
      mad_z_score=round(mad_z, 2),
      best_usgs_match=best_usgs_id,
      best_usgs_sam_deg=best_sam_deg,
      s2_spectrum=s2_spec,
      aster_swir_spectrum=aster_swir_spec,
      aster_tir_indices=aster_tir_idx,
      gates=gates,
      economic_context=econ,
      emit_granules=emit_refs,
      rgb_thumbnail_relpath=rgb_rel,
      swir_thumbnail_relpath=swir_rel,
      scenes_used={
          's2_primary': primary.scene_id,
          's2_secondary': secondary.scene_id if secondary else 'none',
          'aster': aster.scene_id if aster else 'none',
      },
  )


def run_discovery_pipeline(
    backend: SatelliteBackend,
    corridors: Sequence[CorridorSpec],
    output_dir: str,
    config: models.DiscoveryConfig = models.DiscoveryConfig(),
    region_config: RegionConfig | None = None,
    boundary_index: boundaries.RegionBoundaryIndex | None = None,
) -> tuple[list[models.RegionScanSummary], list[models.CandidateTarget]]:
  """Executes the end-to-end 3-pass discovery loop and exports all artifacts."""
  os.makedirs(output_dir, exist_ok=True)
  os.makedirs(os.path.join(output_dir, 'rasters'), exist_ok=True)
  os.makedirs(os.path.join(output_dir, 'thumbnails'), exist_ok=True)
  if boundary_index is not None:
    boundary_index.export_simplified_geojson(
        os.path.join(output_dir, 'boundaries.geojson')
    )

  summaries: list[models.RegionScanSummary] = []
  all_targets: list[models.CandidateTarget] = []

  for corridor in corridors:
    logger.info(
        '=== Pass 1 Coarse Scan: %s (%s, %.0f km^2) ===',
        corridor.name,
        corridor.corridor_id,
        corridor.bbox.area_km2(),
    )
    lon_grid, lat_grid, _, _ = grid.make_wgs84_grid(
        corridor.bbox, config.coarse_pixel_size_m
    )
    if boundary_index is not None:
      region_mask = boundary_index.region_mask(lon_grid, lat_grid)
      region_area_frac = float(np.mean(region_mask))
    else:
      region_mask = np.ones(lon_grid.shape, dtype=bool)
      region_area_frac = 1.0

    dem = backend.fetch_dem(corridor.bbox, config.coarse_pixel_size_m)
    s2_post = backend.fetch_sentinel2_season(
        corridor.bbox, config.coarse_pixel_size_m, 'primary'
    )
    s2_pre = backend.fetch_sentinel2_season(
        corridor.bbox, config.coarse_pixel_size_m, 'secondary'
    )
    if s2_post is None and s2_pre is None:
      logger.warning(
          'Skipping %s: no Sentinel-2 scenes available.', corridor.corridor_id
      )
      continue
    primary = s2_post if s2_post is not None else s2_pre
    secondary = s2_pre if s2_post is not None else None
    assert primary is not None

    aster = (
        backend.fetch_aster_swir_tir(
            corridor.bbox, config.coarse_pixel_size_m, max_scenes=3
        )
        if config.include_aster_coarse
        else None
    )
    terrain = terrain_physics.compute_terrain_metrics(
        dem, pixel_size_m=config.coarse_pixel_size_m
    )
    prospect = spectral.compute_prospectivity(
        s2_primary=primary,
        terrain=terrain,
        s2_secondary=secondary,
        aster=aster,
        max_ndvi=config.coarse_max_ndvi,
        suppress_carbonates=config.suppress_pass1_carbonates,
    )
    effective_bare_mask = prospect.bare_rock_mask & region_mask
    region_px = max(int(np.sum(region_mask)), 1)
    bare_frac = float(np.sum(effective_bare_mask)) / region_px
    in_region_area_km2 = corridor.bbox.area_km2() * region_area_frac
    logger.info(
        'Corridor %s: %.0f km^2 in region (%.1f%% of bbox), bare-rock=%.1f%%',
        corridor.corridor_id,
        in_region_area_km2,
        region_area_frac * 100.0,
        bare_frac * 100.0,
    )

    opt_peg = np.where(region_mask, prospect.pegmatite_score, np.nan)
    opt_hyd = np.where(region_mask, prospect.hydrothermal_score, np.nan)
    opt_mg_raw = (
        prospect.mg_carbonate_score
        if prospect.mg_carbonate_score is not None
        else np.zeros_like(prospect.pegmatite_score)
    )
    opt_fe_raw = (
        prospect.stratiform_iron_score
        if prospect.stratiform_iron_score is not None
        else np.zeros_like(prospect.hydrothermal_score)
    )
    peg_clipped = opt_peg
    hyd_clipped = opt_hyd
    mg_clipped = np.where(region_mask, opt_mg_raw, np.nan)
    fe_clipped = np.where(region_mask, opt_fe_raw, np.nan)
    seeding_mask = effective_bare_mask
    extra_npz: dict[str, np.ndarray] = {}

    if config.enable_sar_fusion:
      fetch_sar_fn = getattr(backend, 'fetch_dual_frequency_sar', None)
      sar_stack = (
          fetch_sar_fn(corridor.bbox, config.coarse_pixel_size_m)
          if callable(fetch_sar_fn)
          else None
      )
      if sar_stack is not None:
        sar_res = sar_physics.compute_sar_structural_prospectivity(
            sar=sar_stack,
            terrain=terrain,
            pixel_size_m=config.coarse_pixel_size_m,
            region_mask=region_mask,
        )
        fused = sar_physics.fuse_optical_and_sar(
            optical_peg=prospect.pegmatite_score,
            optical_hyd=prospect.hydrothermal_score,
            bare_rock_mask=effective_bare_mask,
            sar_result=sar_res,
            pixel_size_m=config.coarse_pixel_size_m,
            region_mask=region_mask,
        )
        peg_clipped = fused.pegmatite_score
        hyd_clipped = fused.hydrothermal_score
        mg_clipped = sar_physics.fuse_single_track_with_sar(
            opt_mg_raw,
            effective_bare_mask,
            sar_res,
            pixel_size_m=config.coarse_pixel_size_m,
            region_mask=region_mask,
        )
        fe_clipped = sar_physics.fuse_single_track_with_sar(
            opt_fe_raw,
            effective_bare_mask,
            sar_res,
            pixel_size_m=config.coarse_pixel_size_m,
            region_mask=region_mask,
        )
        seeding_mask = fused.observable_mask
        extra_npz = {
            'sar_structural_score': fused.sar_structural_score,
            'sar_valid_mask': fused.sar_valid_mask.astype(np.uint8),
            'observable_mask': fused.observable_mask.astype(np.uint8),
            'optical_pegmatite_score': opt_peg.astype(np.float32),
            'optical_hydrothermal_score': opt_hyd.astype(np.float32),
        }

    raster_rel = f'rasters/{corridor.corridor_id}.npz'
    npz_out = os.path.join(output_dir, raster_rel)
    npz_payload: dict[str, np.ndarray] = {
        'bbox': np.array(corridor.bbox.as_tuple(), dtype=np.float64),
        'pegmatite_score': peg_clipped,
        'hydrothermal_score': hyd_clipped,
        'mg_carbonate_score': mg_clipped.astype(np.float32),
        'stratiform_iron_score': fe_clipped.astype(np.float32),
        'bare_rock_mask': effective_bare_mask.astype(np.uint8),
    }
    npz_payload.update(extra_npz)
    np.savez_compressed(npz_out, **npz_payload)

    track_maps = {
        'pegmatite_leucogranite': peg_clipped,
        'hydrothermal_alteration': hyd_clipped,
        'mg_carbonate_talc': mg_clipped,
        'stratiform_iron': fe_clipped,
    }
    seeds: list[models.CoarseCandidate] = []
    for track_name in config.tracks:
      if track_name not in track_maps:
        continue
      seeds.extend(
          seeding.extract_stratified_coarse_candidates(
              corridor.corridor_id,
              track_name,
              track_maps[track_name],
              seeding_mask,
              lon_grid,
              lat_grid,
              terrain.elevation_m,
              max_candidates=config.candidates_per_track,
              min_separation_km=config.min_separation_km,
              min_score_floor=config.min_score_floor,
              stratify_elevation_m=config.stratify_elevation_m,
          )
      )

    logger.info(
        'Pass 2 Drill-Down (%s): verifying %d seeds at %.0f m...',
        corridor.corridor_id,
        len(seeds),
        config.fine_pixel_size_m,
    )
    corridor_targets: list[models.CandidateTarget] = []
    track_prefixes = {
        'pegmatite_leucogranite': 'PEG',
        'hydrothermal_alteration': 'HYD',
        'mg_carbonate_talc': 'MGC',
        'stratiform_iron': 'FE',
    }
    track_counts: dict[str, int] = {}
    for seed in seeds:
      pref = track_prefixes.get(seed.mineral_system, 'TRK')
      track_counts[pref] = track_counts.get(pref, 0) + 1
      tid = f'{corridor.corridor_id.upper()}_{pref}_{track_counts[pref]:02d}'
      target = drill_down_candidate(
          backend,
          corridor,
          seed,
          tid,
          config,
          output_dir,
          region_config=region_config,
          boundary_index=boundary_index,
      )
      if target is not None:
        corridor_targets.append(target)

    all_targets.extend(corridor_targets)
    summaries.append(
        models.RegionScanSummary(
            region_id=corridor.corridor_id,
            name=corridor.name,
            province=corridor.admin_unit,
            bbox=corridor.bbox.as_tuple(),
            area_km2=round(in_region_area_km2, 1),
            bare_rock_fraction=round(bare_frac, 4),
            s2_post_scene=primary.scene_id,
            s2_pre_scene=secondary.scene_id if secondary else 'none',
            aster_scene=aster.scene_id if aster else 'none',
            verified_count=sum(
                1 for t in corridor_targets if t.verdict == 'VERIFIED_CANDIDATE'
            ),
            provisional_count=sum(
                1 for t in corridor_targets if t.verdict == 'PROVISIONAL_TARGET'
            ),
            falsified_count=sum(
                1 for t in corridor_targets if t.verdict == 'FALSIFIED_REJECTED'
            ),
            raster_npz_relpath=raster_rel,
        )
    )

  verdict_order = {
      'VERIFIED_CANDIDATE': 0,
      'PROVISIONAL_TARGET': 1,
      'FALSIFIED_REJECTED': 2,
  }
  all_targets.sort(
      key=lambda t: (verdict_order.get(t.verdict, 3), -t.fine_score)
  )
  artifacts.write_discovery_outputs(
      output_dir, summaries, all_targets, region_config=region_config
  )
  return summaries, all_targets
