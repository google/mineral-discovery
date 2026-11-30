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

"""Unit tests for terrain, optical spectroscopy, and 4-track scoring."""

import unittest

from mineral_discovery.physics import AsterStack
from mineral_discovery.physics import compute_prospectivity
from mineral_discovery.physics import compute_terrain_metrics
from mineral_discovery.physics import continuum_removed_band_depth
from mineral_discovery.physics import match_best_usgs_endmember
from mineral_discovery.physics import Sentinel2Stack
from mineral_discovery.physics import USGS_ENDMEMBERS
import numpy as np


class SpectralPhysicsTest(unittest.TestCase):

  def _make_s2(self, shape: tuple[int, int] = (32, 32)) -> Sentinel2Stack:
    h, w = shape
    return Sentinel2Stack(
        blue=np.full((h, w), 0.25, dtype=np.float32),
        green=np.full((h, w), 0.30, dtype=np.float32),
        red=np.full((h, w), 0.35, dtype=np.float32),
        nir08=np.full((h, w), 0.37, dtype=np.float32),
        swir16=np.full((h, w), 0.42, dtype=np.float32),
        swir22=np.full((h, w), 0.36, dtype=np.float32),
        scl=np.full((h, w), 5, dtype=np.uint8),
        sun_azimuth_deg=160.0,
        sun_zenith_deg=35.0,
        scene_id='S2_TEST',
        acquisition_date='2024-10-15',
    )

  def test_four_track_prospectivity_and_carbonate_suppression(self) -> None:
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w]
    dem = (3500.0 + 4.0 * yy + 2.0 * xx).astype(np.float32)
    terrain = compute_terrain_metrics(dem, pixel_size_m=40.0)
    s2 = self._make_s2((h, w))
    # Inject a bright ironstone anomaly in bottom-right and felsic patch in center
    s2.red[20:26, 20:26] = 0.28
    s2.blue[20:26, 20:26] = 0.06
    s2.nir08[20:26, 20:26] = 0.12
    s2.swir16[20:26, 20:26] = 0.30

    aster_swir = np.full((6, h, w), 0.50, dtype=np.float32)
    # Carbonate cliff in top-left (strong B8 absorption -> high RBD8)
    aster_swir[4, 2:8, 2:8] = 0.25
    aster_tir = np.full((5, h, w), 8.0, dtype=np.float32)
    aster = AsterStack(aster_swir, aster_tir, 'ASTER_TEST', '2005-10-10')

    res_raw = compute_prospectivity(
        s2, terrain, aster=aster, suppress_carbonates=False
    )
    res_sup = compute_prospectivity(
        s2, terrain, aster=aster, suppress_carbonates=True
    )
    self.assertIsNotNone(res_raw.mg_carbonate_score)
    self.assertIsNotNone(res_raw.stratiform_iron_score)
    self.assertGreater(
        float(np.mean(res_raw.pegmatite_score[2:8, 2:8])),
        float(np.mean(res_sup.pegmatite_score[2:8, 2:8])),
    )
    assert res_raw.stratiform_iron_score is not None
    self.assertGreater(
        float(np.mean(res_raw.stratiform_iron_score[20:26, 20:26])),
        float(np.mean(res_raw.stratiform_iron_score[2:8, 2:8])),
    )

  def test_continuum_removed_sunlit_floor_blocks_shadow(self) -> None:
    wls = np.linspace(2100.0, 2400.0, 41)
    # Sunlit 2200 nm absorption
    sunlit = np.full_like(wls, 0.30)
    sunlit[np.abs(wls - 2200.0) < 15.0] = 0.22
    bd_sun = continuum_removed_band_depth(
        wls,
        sunlit,
        2200.0,
        2120.0,
        2260.0,
        min_continuum=0.08,
        min_abs_drop=0.005,
    )
    self.assertGreater(bd_sun, 0.20)

    # Shadowed 0.03 continuum with same relative dip must return 0.0!
    shadow = sunlit * 0.10
    bd_shd = continuum_removed_band_depth(
        wls,
        shadow,
        2200.0,
        2120.0,
        2260.0,
        min_continuum=0.08,
        min_abs_drop=0.005,
    )
    self.assertEqual(bd_shd, 0.0)

  def test_usgs_endmember_matching(self) -> None:
    ref = USGS_ENDMEMBERS['magnesite_talc_dolomite']
    best_id, sam_deg = match_best_usgs_endmember(
        ref.s2_reflectance, ref.aster_swir_reflectance
    )
    self.assertEqual(best_id, 'magnesite_talc_dolomite')
    self.assertAlmostEqual(sam_deg, 0.0, places=2)


if __name__ == '__main__':
  unittest.main()
