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

"""Unit tests for the Leaflet explorer HTTP server and XYZ tile renderer."""

from http import server
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.request

from mineral_discovery.viewer import make_explorer_handler
from mineral_discovery.viewer import RasterTileStore
from mineral_discovery.viewer.server import load_static_assets
import numpy as np
from PIL import Image


class ViewerTest(unittest.TestCase):

  def test_static_ui_uses_leaflet_and_zero_google_tiles_or_hardcoded_region(
      self,
  ) -> None:
    assets = load_static_assets()
    html = assets['index.html'][0].decode('utf-8')
    self.assertIn('leaflet@1.9.4', html)
    self.assertIn('arcgisonline.com', html)
    self.assertNotIn('tile_engine.js', html)
    self.assertNotIn('googleTiles', html)
    self.assertNotIn('mt0.google.com', html)
    # Must never hardcode a regional center (e.g., Nepal 28.65, 84.25).
    self.assertNotIn('28.65', html)
    self.assertNotIn('84.25', html)
    # Opacity label/readout & exclusive-All multi-select chip helpers.
    self.assertIn('<span>Opacity</span>', html)
    self.assertIn('toggleExclusiveAll', html)
    self.assertIn('class="layer-header"', html)

  def test_http_server_routes_and_southern_hemisphere_initial_bounds(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      os.makedirs(os.path.join(tmpdir, 'rasters'))
      h, w = 24, 24
      np.savez_compressed(
          os.path.join(tmpdir, 'rasters', 'atacama_test.npz'),
          bbox=np.array([-69.15, -22.50, -68.55, -21.95], dtype=np.float64),
          pegmatite_score=np.full((h, w), 0.85, dtype=np.float32),
          hydrothermal_score=np.full((h, w), 0.78, dtype=np.float32),
          mg_carbonate_score=np.full((h, w), 0.88, dtype=np.float32),
          stratiform_iron_score=np.full((h, w), 0.82, dtype=np.float32),
          bare_rock_mask=np.ones((h, w), dtype=np.uint8),
      )
      with open(os.path.join(tmpdir, 'discovery_report.json'), 'w') as f:
        json.dump(
            {
                'regions': [{
                    'region_id': 'atacama_test',
                    'name': 'Atacama Test',
                    'bbox': [-69.15, -22.50, -68.55, -21.95],
                }],
                'targets': [],
            },
            f,
        )
      with open(os.path.join(tmpdir, 'boundaries.geojson'), 'w') as f:
        json.dump({'type': 'FeatureCollection', 'features': []}, f)

      store = RasterTileStore(tmpdir)
      self.assertEqual(store.bounds_wgs84(), (-69.15, -22.50, -68.55, -21.95))
      handler_cls = make_explorer_handler(
          tmpdir,
          store,
          load_static_assets(),
          region_meta={'ui_title': 'Atacama Explorer'},
      )
      httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), handler_cls)
      port = httpd.server_address[1]
      thread = threading.Thread(target=httpd.serve_forever, daemon=True)
      thread.start()
      try:
        base = f'http://127.0.0.1:{port}'
        with urllib.request.urlopen(f'{base}/') as resp:
          page = resp.read().decode('utf-8')
          self.assertIn('window.__EXPLORER_INITIAL_BOUNDS__', page)
          self.assertIn('-22.5', page)
          self.assertIn('-69.15', page)
        with urllib.request.urlopen(f'{base}/api/config') as resp:
          cfg = json.loads(resp.read().decode('utf-8'))
          self.assertEqual(cfg['ui_title'], 'Atacama Explorer')
          self.assertEqual(
              cfg['initial_bounds'], [[-22.5, -69.15], [-21.95, -68.55]]
          )
          self.assertAlmostEqual(cfg['initial_center'][0], -22.225, places=3)
          self.assertAlmostEqual(cfg['initial_center'][1], -68.85, places=3)
          self.assertEqual(
              set(cfg['available_layers']),
              {
                  'pegmatite',
                  'hydrothermal',
                  'mg_carbonate',
                  'stratiform_iron',
                  'bare_rock',
              },
          )
        with urllib.request.urlopen(f'{base}/api/boundaries') as resp:
          self.assertEqual(resp.headers.get('Cache-Control'), 'no-cache')
          gj = json.loads(resp.read().decode('utf-8'))
          self.assertEqual(gj['type'], 'FeatureCollection')
        for layer in (
            'pegmatite',
            'hydrothermal',
            'mg_carbonate',
            'stratiform_iron',
            'bare_rock',
        ):
          # Tile (z=7, x=39, y=72) intersects lon -69.15..-68.55, lat -22.5..-21.95
          with urllib.request.urlopen(f'{base}/tiles/{layer}/7/39/72.png') as r:
            raw = r.read()
          img = Image.open(io.BytesIO(raw))
          self.assertEqual(img.size, (256, 256))
          self.assertGreater(int(np.array(img)[:, :, 3].max()), 0)
      finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == '__main__':
  unittest.main()
