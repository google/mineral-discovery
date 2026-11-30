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

"""Unit tests for the windowed Cloud-Optimized GeoTIFF reader."""

import os
import tempfile
import unittest

from mineral_discovery.geo import GeoBBox
from mineral_discovery.geo import latlon_to_utm
from mineral_discovery.geo import make_wgs84_grid
from mineral_discovery.geo import read_cog_window
import numpy as np
import tifffile


class CogReaderTest(unittest.TestCase):

  def test_read_epsg4326_tiled_geotiff(self) -> None:
    data = np.arange(64 * 64, dtype=np.float32).reshape(64, 64) + 10.0
    transform = [0.01, 0.0, 84.0, 0.0, -0.01, 29.0]
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'dem.tif')
      tifffile.imwrite(path, data, tile=(32, 32))
      bbox = GeoBBox(84.1, 28.5, 84.5, 28.9)
      lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m=2000.0)
      out = read_cog_window(
          path,
          lon_g,
          lat_g,
          desired_pixel_size_m=2000.0,
          stac_epsg=4326,
          stac_transform=transform,
          nodata=0.0,
          scale=1.0,
          offset=0.0,
      )
      self.assertEqual(out.shape, lon_g.shape)
      self.assertTrue(np.all(np.isfinite(out)))
      self.assertGreater(float(np.min(out)), 10.0)

  def test_read_southern_utm_multiband_geotiff(self) -> None:
    e0, n0 = latlon_to_utm(
        np.array([-69.0]), np.array([-22.0]), zone=19, northern=False
    )
    x_origin = float(e0[0])
    y_origin = float(n0[0])
    arr = np.zeros((3, 64, 64), dtype=np.uint16)
    arr[0] = 1000
    arr[1] = 2000
    arr[2] = 3000
    transform = [100.0, 0.0, x_origin, 0.0, -100.0, y_origin]
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'south_utm.tif')
      tifffile.imwrite(path, arr, planarconfig='separate')
      bbox = GeoBBox(-68.99, -22.04, -68.95, -22.01)
      lon_g, lat_g, _, _ = make_wgs84_grid(bbox, pixel_size_m=300.0)
      out = read_cog_window(
          path,
          lon_g,
          lat_g,
          desired_pixel_size_m=300.0,
          stac_epsg=32719,
          stac_transform=transform,
          nodata=0.0,
          scale=0.0001,
          offset=0.0,
          nearest=True,
      )
      self.assertEqual(out.shape, (3, *lon_g.shape))
      self.assertAlmostEqual(float(np.nanmedian(out[0])), 0.1, places=3)
      self.assertAlmostEqual(float(np.nanmedian(out[2])), 0.3, places=3)


if __name__ == '__main__':
  unittest.main()
