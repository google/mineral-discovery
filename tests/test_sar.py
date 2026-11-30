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

"""Unit tests for dual-frequency L+C sub-canopy SAR structural geophysics."""

import unittest

from mineral_discovery.physics import calibrate_palsar_dn_to_db
from mineral_discovery.physics import compute_sar_structural_prospectivity
from mineral_discovery.physics import compute_terrain_metrics
from mineral_discovery.physics import fuse_optical_and_sar
from mineral_discovery.physics import fuse_single_track_with_sar
from mineral_discovery.physics import linear_gamma0_to_db
from mineral_discovery.physics import SarStack
import numpy as np


class SarPhysicsTest(unittest.TestCase):

  def test_calibration_formulas(self) -> None:
    dn = np.array([[0.0, 1.0, 3162.2777]], dtype=np.float32)
    db = calibrate_palsar_dn_to_db(dn, cf_db=-83.0, nodata=1.0)
    self.assertTrue(np.isnan(db[0, 0]))
    self.assertTrue(np.isnan(db[0, 1]))
    self.assertAlmostEqual(float(db[0, 2]), -13.0, delta=0.05)

    lin = np.array([[-32768.0, 0.1]], dtype=np.float32)
    cdb = linear_gamma0_to_db(lin)
    self.assertTrue(np.isnan(cdb[0, 0]))
    self.assertAlmostEqual(float(cdb[0, 1]), -10.0, places=3)

  def test_sar_structure_and_multimodal_fusion(self) -> None:
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w]
    dem = (1800.0 + 18.0 * yy + 6.0 * xx).astype(np.float32)
    terrain = compute_terrain_metrics(dem, pixel_size_m=100.0)

    rng = np.random.default_rng(7)
    hh = (-11.0 + 0.3 * rng.standard_normal((h, w))).astype(np.float32)
    hv = (-18.0 + 0.3 * rng.standard_normal((h, w))).astype(np.float32)
    # Inject conjugate fault intersection at (24, 24)
    hh[22:26, :] += 3.5
    hh[:, 22:26] += 3.5
    vv = (hh - 2.0).astype(np.float32)

    stack = SarStack(
        lband_hh_db=hh,
        lband_hv_db=hv,
        lband_valid_mask=np.ones((h, w), dtype=bool),
        cband_vv_db=vv,
        cband_vh_db=hv,
        cband_valid_mask=np.ones((h, w), dtype=bool),
    )
    region_mask = np.ones((h, w), dtype=bool)
    region_mask[:4, :] = False
    sar_res = compute_sar_structural_prospectivity(
        stack, terrain, pixel_size_m=100.0, region_mask=region_mask
    )
    self.assertFalse(np.any(sar_res.sar_valid_mask[:4, :]))
    self.assertGreater(
        float(sar_res.sar_structural_score[24, 24]),
        float(np.median(sar_res.sar_structural_score[sar_res.sar_valid_mask])),
    )

    bare = np.zeros((h, w), dtype=bool)
    bare[10:18, 10:18] = True
    opt = np.where(bare, 0.72, 0.0).astype(np.float32)
    fused = fuse_optical_and_sar(
        opt, opt, bare, sar_res, pixel_size_m=100.0, region_mask=region_mask
    )
    self.assertTrue(np.all(np.isnan(fused.pegmatite_score[:4, :])))
    self.assertGreater(int(np.sum(fused.observable_mask)), int(np.sum(bare)))
    single = fuse_single_track_with_sar(
        opt, bare, sar_res, pixel_size_m=100.0, region_mask=region_mask
    )
    np.testing.assert_allclose(
        single[region_mask], fused.pegmatite_score[region_mask], atol=1e-5
    )


if __name__ == '__main__':
  unittest.main()
