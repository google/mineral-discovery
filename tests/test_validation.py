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

"""Unit tests for strictly blind ground-truth validation metrics and loader."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from mineral_discovery.validation import evaluate_frozen_scan
from mineral_discovery.validation import format_blind_validation_markdown
from mineral_discovery.validation import GroundTruthLocality
from mineral_discovery.validation import load_ground_truth_json
from mineral_discovery.validation import mann_whitney_roc_auc
import numpy as np

_CONFIGS_DIR = Path(__file__).parent.parent / 'configs'


class ValidationTest(unittest.TestCase):

  def test_load_nepal_ground_truth_json(self) -> None:
    locs = load_ground_truth_json(_CONFIGS_DIR / 'nepal_ground_truth.json')
    self.assertEqual(len(locs), 26)
    suites = {loc.suite for loc in locs}
    self.assertIn('east_midhill', suites)
    self.assertIn('central_industrial_iron', suites)
    self.assertIn('trans_himalaya', suites)

  def test_mann_whitney_roc_auc(self) -> None:
    self.assertAlmostEqual(
        mann_whitney_roc_auc(np.array([0.8, 0.9]), np.array([0.1, 0.2])), 1.0
    )
    self.assertAlmostEqual(
        mann_whitney_roc_auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])), 0.5
    )

  def test_evaluate_synthetic_frozen_scan(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      os.makedirs(os.path.join(tmpdir, 'rasters'))
      h, w = 40, 40
      mg = np.full((h, w), 0.30, dtype=np.float32)
      mg[18:22, 18:22] = 0.92
      bare = np.ones((h, w), dtype=np.uint8)
      np.savez_compressed(
          os.path.join(tmpdir, 'rasters', 'belt_a.npz'),
          bbox=np.array([10.0, 10.0, 10.4, 10.4], dtype=np.float64),
          pegmatite_score=np.full((h, w), 0.30, dtype=np.float32),
          hydrothermal_score=np.full((h, w), 0.30, dtype=np.float32),
          mg_carbonate_score=mg,
          stratiform_iron_score=np.full((h, w), 0.30, dtype=np.float32),
          bare_rock_mask=bare,
      )
      report = {
          'regions': [{
              'region_id': 'belt_a',
              'raster_npz_relpath': 'rasters/belt_a.npz',
          }],
          'targets': [{
              'target_id': 'BELT_A_MGC_01',
              'lon': 10.2,
              'lat': 10.2,
              'verdict': 'VERIFIED_CANDIDATE',
          }],
      }
      with open(os.path.join(tmpdir, 'discovery_report.json'), 'w') as f:
        json.dump(report, f)

      locs = [
          GroundTruthLocality(
              locality_id='mine_1',
              name='Test Magnesite Mine',
              district='DistrictA',
              suite='suite_a',
              expected_region_id='belt_a',
              lat=10.2,
              lon=10.2,
              mineral_system='mg_carbonate_talc',
              deposit_style='hard_rock',
              commodities='Magnesite',
              source='Published Survey',
          )
      ]
      summary = evaluate_frozen_scan(tmpdir, localities=locs, suite='suite_a')
      self.assertEqual(summary.in_bbox_hard_rock, 1)
      self.assertGreater(summary.pixel_roc_auc_hard_rock_2km or 0.0, 0.90)
      self.assertEqual(summary.surviving_within_5km_hard_rock, 1)
      md = format_blind_validation_markdown(summary)
      self.assertIn('Test Magnesite Mine', md)


if __name__ == '__main__':
  unittest.main()
