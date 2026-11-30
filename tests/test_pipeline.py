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

"""End-to-end unit tests for the 3-pass pipeline on a custom non-Nepal region."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from mineral_discovery.config import load_region_config
from mineral_discovery.config import resolve_corridors
from mineral_discovery.geo import GeoBBox
from mineral_discovery.geo import make_wgs84_grid
from mineral_discovery.physics import AsterStack
from mineral_discovery.physics import Sentinel2Stack
from mineral_discovery.pipeline import classify_verdict
from mineral_discovery.pipeline import DiscoveryConfig
from mineral_discovery.pipeline import GateVerdict
from mineral_discovery.pipeline import resolve_tracks
from mineral_discovery.pipeline import run_discovery_pipeline
from mineral_discovery.sensors import EmitGranuleRef
import numpy as np

_CONFIGS_DIR = Path(__file__).parent.parent / 'configs'


class _SyntheticBackend:
  """Deterministic synthetic backend for fast offline pipeline verification."""

  def fetch_dem(self, bbox: GeoBBox, pixel_size_m: float) -> np.ndarray:
    lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m)
    h, w = lon_g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (3200.0 + 8.0 * yy + 5.0 * xx).astype(np.float32)

  def fetch_sentinel2_season(
      self, bbox: GeoBBox, pixel_size_m: float, season: str
  ) -> Sentinel2Stack:
    lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m)
    h, w = lon_g.shape
    blue = np.full((h, w), 0.24, dtype=np.float32)
    green = np.full((h, w), 0.28, dtype=np.float32)
    red = np.full((h, w), 0.30, dtype=np.float32)
    nir = np.full((h, w), 0.32, dtype=np.float32)
    s16 = np.full((h, w), 0.36, dtype=np.float32)
    s22 = np.full((h, w), 0.33, dtype=np.float32)
    # Place a bright persistent Al-OH pegmatite outcrop near grid center
    cy, cx = h // 2, w // 2
    r = max(2, min(h, w) // 10)
    blue[cy - r : cy + r, cx - r : cx + r] = 0.48
    green[cy - r : cy + r, cx - r : cx + r] = 0.56
    red[cy - r : cy + r, cx - r : cx + r] = 0.60
    nir[cy - r : cy + r, cx - r : cx + r] = 0.64
    s16[cy - r : cy + r, cx - r : cx + r] = 0.72
    s22[cy - r : cy + r, cx - r : cx + r] = 0.42
    return Sentinel2Stack(
        blue=blue,
        green=green,
        red=red,
        nir08=nir,
        swir16=s16,
        swir22=s22,
        scl=np.full((h, w), 5, dtype=np.uint8),
        sun_azimuth_deg=35.0,
        sun_zenith_deg=32.0,
        scene_id=f'SYN_{season}',
        acquisition_date='2024-05-15',
    )

  def fetch_aster_swir_tir(
      self, bbox: GeoBBox, pixel_size_m: float, max_scenes: int = 3
  ) -> AsterStack:
    del max_scenes
    lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m)
    h, w = lon_g.shape
    swir = np.full((6, h, w), 0.55, dtype=np.float32)
    cy, cx = h // 2, w // 2
    r = max(2, min(h, w) // 10)
    swir[2, cy - r : cy + r, cx - r : cx + r] = 0.36  # 2209 nm Al-OH dip
    tir = np.full((5, h, w), 8.0, dtype=np.float32)
    tir[1, cy - r : cy + r, cx - r : cx + r] = 8.4  # Quartz QI > 1
    return AsterStack(swir, tir, 'SYN_ASTER', '2005-05-01')

  def query_nasa_emit_granules(
      self, lon: float, lat: float, radius_deg: float = 0.05, limit: int = 5
  ) -> tuple[EmitGranuleRef, ...]:
    del lon, lat, radius_deg, limit
    return (
        EmitGranuleRef(
            granule_id='EMIT_L2A_RFL_001_20240501T150000_2412210_001',
            time_start='2024-05-01T15:00:00Z',
            reflectance_url='https://example.org/emit.nc',
            browse_url='',
        ),
    )


class PipelineTest(unittest.TestCase):

  def test_resolve_tracks_and_verdict_logic(self) -> None:
    self.assertEqual(len(resolve_tracks(['all4'])), 4)
    gates_ok = [
        GateVerdict(f'G{i}', 'T', 'PASS', '', '', '') for i in range(4)
    ] + [GateVerdict('G5', 'T', 'WARN', '', '', '')]
    self.assertEqual(classify_verdict(gates_ok), 'VERIFIED_CANDIDATE')
    gates_rej = gates_ok[:-1] + [GateVerdict('G5', 'T', 'REJECT', '', '', '')]
    self.assertEqual(classify_verdict(gates_rej), 'FALSIFIED_REJECTED')

  def test_end_to_end_pipeline_on_custom_atacama_config(self) -> None:
    region_cfg = load_region_config(_CONFIGS_DIR / 'atacama.json')
    corridors = resolve_corridors(region_cfg, ['all'])
    cfg = DiscoveryConfig(
        coarse_pixel_size_m=2000.0,
        fine_pixel_size_m=150.0,
        drill_half_width_km=3.0,
        candidates_per_track=2,
        tracks=('pegmatite_leucogranite',),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      summaries, targets = run_discovery_pipeline(
          backend=_SyntheticBackend(),
          corridors=corridors,
          output_dir=tmpdir,
          config=cfg,
          region_config=region_cfg,
          boundary_index=None,
      )
      self.assertEqual(len(summaries), 1)
      self.assertGreaterEqual(len(targets), 1)
      self.assertEqual(targets[0].verdict, 'VERIFIED_CANDIDATE')
      self.assertLess(targets[0].lat, 0.0)
      with open(os.path.join(tmpdir, 'discovery_report.json')) as f:
        report = json.load(f)
      self.assertEqual(
          report['region_metadata']['ui_title'],
          'Atacama Mineral Discovery Explorer',
      )
      self.assertTrue(os.path.isfile(os.path.join(tmpdir, 'targets.geojson')))
      self.assertTrue(os.path.isfile(os.path.join(tmpdir, 'summary.md')))
      self.assertTrue(
          os.path.isfile(os.path.join(tmpdir, targets[0].rgb_thumbnail_relpath))
      )


if __name__ == '__main__':
  unittest.main()
