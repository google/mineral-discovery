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

"""Unit tests for global WGS 84 grid math and Northern/Southern UTM projections."""

import unittest

from mineral_discovery.geo import bbox_around_point
from mineral_discovery.geo import GeoBBox
from mineral_discovery.geo import haversine_km
from mineral_discovery.geo import latlon_to_utm
from mineral_discovery.geo import make_wgs84_grid
from mineral_discovery.geo import utm_epsg_for_point
from mineral_discovery.geo import utm_to_latlon
from mineral_discovery.geo import utm_zone_from_epsg
import numpy as np


class GridTest(unittest.TestCase):

  def test_utm_epsg_global_north_and_south(self) -> None:
    self.assertEqual(utm_epsg_for_point(83.9, 29.0), 32644)
    self.assertEqual(utm_epsg_for_point(84.2, 28.8), 32645)
    self.assertEqual(utm_epsg_for_point(-68.9, -22.2), 32719)
    self.assertEqual(utm_zone_from_epsg(32645), (45, True))
    self.assertEqual(utm_zone_from_epsg(32719), (19, False))
    with self.assertRaises(ValueError):
      utm_zone_from_epsg(4326)

  def test_utm_roundtrip_north_and_south(self) -> None:
    for lon_val, lat_val in [(84.15, 28.78), (82.35, 29.65), (-68.85, -22.25)]:
      epsg = utm_epsg_for_point(lon_val, lat_val)
      zone, northern = utm_zone_from_epsg(epsg)
      e, n = latlon_to_utm(
          np.array([lon_val]), np.array([lat_val]), zone=zone, northern=northern
      )
      lon_rt, lat_rt = utm_to_latlon(e, n, zone=zone, northern=northern)
      self.assertAlmostEqual(float(lon_rt[0]), lon_val, places=7)
      self.assertAlmostEqual(float(lat_rt[0]), lat_val, places=7)

  def test_haversine_and_grid_dimensions(self) -> None:
    d_km = haversine_km(84.0, 28.0, 84.0, 29.0)
    self.assertAlmostEqual(d_km, 111.19, delta=0.5)
    bbox = bbox_around_point(-68.85, -22.25, half_width_km=1.5)
    self.assertTrue(bbox.contains(-68.85, -22.25))
    self.assertGreater(bbox.area_km2(), 8.0)
    lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m=100.0)
    self.assertEqual(lon_g.shape, lat_g.shape)
    self.assertGreater(lon_g.shape[0], 20)
    # Rows run north-to-south
    self.assertGreater(float(lat_g[0, 0]), float(lat_g[-1, 0]))
    self.assertGreater(GeoBBox(0, 0, 1, 1).area_km2(), 12000.0)


if __name__ == '__main__':
  unittest.main()
