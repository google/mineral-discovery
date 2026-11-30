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

"""Unit tests for NASA EMIT 285-band spectrum verification & shadow floor."""

import unittest

from mineral_discovery.emit import analyze_emit_spectrum
from mineral_discovery.emit import decode_nc_string
from mineral_discovery.emit import parse_dmr_geometry
from mineral_discovery.emit import unmix_partial_vegetation
import numpy as np


class EmitTest(unittest.TestCase):

  def _base_spectrum(
      self, level: float = 0.35
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wls = np.linspace(380.0, 2500.0, 285)
    rfl = np.full(285, level, dtype=np.float64)
    good = np.ones(285, dtype=np.int32)
    return wls, rfl, good

  def test_parse_dmr_and_decode_nc_string(self) -> None:
    xml = b"""
    <Dataset>
      <Dimension name="ortho_y" size="1000"/>
      <Dimension name="ortho_x" size="1200"/>
      <Dimension name="downtrack" size="1280"/>
      <Dimension name="crosstrack" size="1242"/>
      <Attribute name="geotransform" type="Float64">
        <Value>83.5</Value><Value>0.00054</Value><Value>0.0</Value>
        <Value>29.5</Value><Value>0.0</Value><Value>-0.00054</Value>
      </Attribute>
    </Dataset>"""
    geom = parse_dmr_geometry(xml)
    self.assertEqual(geom.ortho_x, 1200)
    self.assertAlmostEqual(geom.lon0, 83.5)
    self.assertEqual(
        decode_nc_string(np.array([b'M', b'u', b's', b'c', b'\x00'])), 'Musc'
    )

  def test_shadow_continuum_floor_prevents_false_pass(self) -> None:
    wls, rfl, good = self._base_spectrum(level=0.03)
    # Deep relative dip at 880 nm in deep topographic cliff shadow
    rfl[np.abs(wls - 880.0) < 35.0] = 0.015
    res = analyze_emit_spectrum(
        wls,
        rfl,
        good,
        mineral_system='stratiform_iron',
        jpl_group1_mineral='Hematite',
        jpl_group1_depth=0.25,
    )
    self.assertTrue(res.is_shadow)
    self.assertEqual(res.bd_fe_880, 0.0)
    self.assertEqual(res.gate_verdict.status, 'WARN')

  def test_all_four_tracks_sunlit_verification(self) -> None:
    # Track 1: Pegmatite Al-OH 2200 nm PASS
    wls, rfl, good = self._base_spectrum(0.38)
    rfl[np.abs(wls - 2200.0) < 18.0] = 0.28
    res_peg = analyze_emit_spectrum(wls, rfl, good, 'pegmatite_leucogranite')
    self.assertEqual(res_peg.gate_verdict.status, 'PASS')

    # Track 3: Magnesite 2300 nm PASS vs ordinary Calcite 2335 nm WARN
    wls, rfl_mg, good = self._base_spectrum(0.40)
    rfl_mg[np.abs(wls - 2302.0) < 15.0] = 0.28
    res_mg = analyze_emit_spectrum(wls, rfl_mg, good, 'mg_carbonate_talc')
    self.assertEqual(res_mg.gate_verdict.status, 'PASS')
    self.assertIn('Magnesite', res_mg.gate_verdict.rationale)

    wls, rfl_cal, good = self._base_spectrum(0.40)
    rfl_cal[np.abs(wls - 2338.0) < 15.0] = 0.30
    res_cal = analyze_emit_spectrum(wls, rfl_cal, good, 'mg_carbonate_talc')
    self.assertEqual(res_cal.gate_verdict.status, 'WARN')

    # Track 4: Hematite 865 nm PASS vs barren rock REJECT
    wls, rfl_fe, good = self._base_spectrum(0.26)
    rfl_fe[np.abs(wls - 868.0) < 35.0] = 0.16
    res_fe = analyze_emit_spectrum(wls, rfl_fe, good, 'stratiform_iron')
    self.assertEqual(res_fe.gate_verdict.status, 'PASS')
    self.assertIn('Hematite', res_fe.gate_verdict.rationale)

    wls, rfl_flat, good = self._base_spectrum(0.28)
    res_rej = analyze_emit_spectrum(wls, rfl_flat, good, 'stratiform_iron')
    self.assertEqual(res_rej.gate_verdict.status, 'REJECT')

  def test_partial_vegetation_unmixing(self) -> None:
    wls, rock, good = self._base_spectrum(0.36)
    rock[np.abs(wls - 2200.0) < 15.0] = 0.25
    veg = np.full(285, 0.12, dtype=np.float64)
    veg[wls < 700.0] = 0.04
    veg[(wls >= 740.0) & (wls <= 1150.0)] = 0.45
    mixed = 0.65 * rock + 0.35 * veg
    unmixed, f_veg = unmix_partial_vegetation(wls, mixed, good, veg)
    self.assertGreater(f_veg, 0.20)
    self.assertLess(f_veg, 0.55)
    self.assertEqual(unmixed.shape, rock.shape)


if __name__ == '__main__':
  unittest.main()
