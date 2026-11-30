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

"""Unit tests for generic polygon masking and boundary classification."""

import json
import os
import tempfile
import unittest

from mineral_discovery.geo import build_polygon_shape
from mineral_discovery.geo import extract_rings_from_geojson_geometry
from mineral_discovery.geo import GeoBBox
from mineral_discovery.geo import grid_in_shape
from mineral_discovery.geo import make_wgs84_grid
from mineral_discovery.geo import point_in_shape
from mineral_discovery.geo import refresh_report_boundaries
from mineral_discovery.geo import RegionBoundaryIndex
import numpy as np


class BoundariesTest(unittest.TestCase):

  def _square_ring(
      self, x0: float, y0: float, x1: float, y1: float
  ) -> np.ndarray:
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64
    )

  def test_polygon_with_hole_and_grid_mask(self) -> None:
    outer = self._square_ring(0.0, 0.0, 4.0, 4.0)
    hole = self._square_ring(1.5, 1.5, 2.5, 2.5)
    shape = build_polygon_shape('RingRegion', 'COUNTRY_BORDER', [outer, hole])
    self.assertTrue(point_in_shape(shape, 0.5, 0.5))
    self.assertFalse(point_in_shape(shape, 2.0, 2.0))
    self.assertFalse(point_in_shape(shape, 5.0, 2.0))

    lon_g, lat_g, _, _ = make_wgs84_grid(GeoBBox(-0.5, -0.5, 4.5, 4.5), 25000.0)
    mask = grid_in_shape(shape, lon_g, lat_g)
    self.assertGreater(int(np.sum(mask)), 0)
    self.assertLess(int(np.sum(mask)), mask.size)

  def test_borderless_and_protected_classification(self) -> None:
    park = build_polygon_shape(
        'Test National Park',
        'NATIONAL_PARK',
        [self._square_ring(1.0, 1.0, 2.0, 2.0)],
    )
    idx = RegionBoundaryIndex(region_border=None, protected_areas=[park])
    self.assertTrue(idx.is_inside_region(99.0, -45.0))
    cls_in = idx.classify_point(1.5, 1.5)
    self.assertTrue(cls_in.is_conservation_area)
    self.assertEqual(cls_in.conservation_status, 'NATIONAL_PARK')
    self.assertEqual(cls_in.nearest_protected_area_km, 0.0)

    cls_out = idx.classify_point(3.0, 1.5)
    self.assertFalse(cls_out.is_conservation_area)
    self.assertEqual(cls_out.conservation_status, 'NON_CONSERVATION')
    self.assertGreater(cls_out.nearest_protected_area_km, 50.0)

  def test_geojson_extraction_and_refresh_boundaries(self) -> None:
    gj = {
        'type': 'Polygon',
        'coordinates': [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
    }
    rings = extract_rings_from_geojson_geometry(gj)
    self.assertEqual(len(rings), 1)
    border = build_polygon_shape('Testland', 'COUNTRY_BORDER', rings)
    park = build_polygon_shape(
        'Alpha CA', 'CONSERVATION_AREA', [self._square_ring(0.2, 0.2, 0.8, 0.8)]
    )
    idx = RegionBoundaryIndex(border, [park])
    with tempfile.TemporaryDirectory() as tmpdir:
      report = {
          'targets': [
              {
                  'target_id': 'T1',
                  'lon': 0.5,
                  'lat': 0.5,
                  'elevation_m': 3000.0,
                  'verdict': 'VERIFIED_CANDIDATE',
                  'economic_context': {},
              },
              {
                  'target_id': 'T2',
                  'lon': 1.5,
                  'lat': 1.5,
                  'elevation_m': 3200.0,
                  'verdict': 'VERIFIED_CANDIDATE',
                  'economic_context': {},
              },
          ]
      }
      with open(os.path.join(tmpdir, 'discovery_report.json'), 'w') as f:
        json.dump(report, f)
      stats = refresh_report_boundaries(tmpdir, idx)
      self.assertEqual(stats['surviving_in_pa'], 1)
      self.assertEqual(stats['surviving_open'], 1)
      self.assertTrue(
          os.path.isfile(os.path.join(tmpdir, 'boundaries.geojson'))
      )


if __name__ == '__main__':
  unittest.main()
