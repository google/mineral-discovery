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

"""Local threaded HTTP server for the open-source Leaflet map explorer."""

from collections.abc import Mapping
from http import server
import json
import logging
import os
from pathlib import Path
import posixpath
import socket
from typing import Any
import urllib.parse

from mineral_discovery.config.loader import region_metadata_dict
from mineral_discovery.config.schema import RegionConfig
from mineral_discovery.viewer.tile_store import RasterTileStore

logger = logging.getLogger(__name__)


def load_static_assets() -> dict[str, tuple[bytes, str]]:
  """Loads bundled HTML UI assets from the viewer/static package directory."""
  static_dir = Path(__file__).parent / 'static'
  index_bytes = (static_dir / 'index.html').read_bytes()
  return {'index.html': (index_bytes, 'text/html; charset=utf-8')}


def infer_initial_bounds(
    output_dir: str,
    tile_store: RasterTileStore | None = None,
    region_config: RegionConfig | None = None,
) -> list[list[float]] | None:
  """Infers Leaflet [[lat_min, lon_min], [lat_max, lon_max]] for a scan."""
  lons: list[float] = []
  lats: list[float] = []

  report_path = os.path.join(output_dir, 'discovery_report.json')
  if os.path.isfile(report_path):
    try:
      with open(report_path, encoding='utf-8') as f:
        report = json.load(f)
      for reg in report.get('regions', ()):
        bbox = reg.get('bbox')
        if isinstance(bbox, list) and len(bbox) == 4:
          lons.extend([float(bbox[0]), float(bbox[2])])
          lats.extend([float(bbox[1]), float(bbox[3])])
      if not lons:
        for tgt in report.get('targets', ()):
          if 'lon' in tgt and 'lat' in tgt:
            lons.append(float(tgt['lon']))
            lats.append(float(tgt['lat']))
    except (OSError, ValueError, TypeError) as exc:
      logger.debug('Could not infer initial bounds from report: %s', exc)

  if not lons and tile_store is not None:
    tb = tile_store.bounds_wgs84()
    if tb is not None:
      lons.extend([tb[0], tb[2]])
      lats.extend([tb[1], tb[3]])

  if not lons and region_config is not None:
    for corridor in region_config.corridors:
      lons.extend([corridor.bbox[0], corridor.bbox[2]])
      lats.extend([corridor.bbox[1], corridor.bbox[3]])

  if not lons or not lats:
    return None
  lat_min, lat_max = min(lats), max(lats)
  lon_min, lon_max = min(lons), max(lons)
  if lat_min == lat_max and lon_min == lon_max:
    lat_min -= 0.05
    lat_max += 0.05
    lon_min -= 0.05
    lon_max += 0.05
  return [[lat_min, lon_min], [lat_max, lon_max]]


def make_explorer_handler(
    output_dir: str,
    tile_store: RasterTileStore,
    static_assets: Mapping[str, tuple[bytes, str]],
    region_meta: Mapping[str, Any] | None = None,
) -> type[server.BaseHTTPRequestHandler]:
  """Creates an HTTP request handler bound to output_dir and tile_store."""
  merged_meta: dict[str, Any] = dict(region_meta or {})
  if 'initial_bounds' not in merged_meta:
    inferred = infer_initial_bounds(output_dir, tile_store=tile_store)
    if inferred is not None:
      merged_meta['initial_bounds'] = inferred
  if 'initial_bounds' in merged_meta and 'initial_center' not in merged_meta:
    b = merged_meta['initial_bounds']
    merged_meta['initial_center'] = [
        round((b[0][0] + b[1][0]) / 2.0, 6),
        round((b[0][1] + b[1][1]) / 2.0, 6),
    ]
  if 'available_layers' not in merged_meta:
    merged_meta['available_layers'] = tile_store.available_layers()
  meta_bytes = json.dumps(merged_meta).encode('utf-8')

  raw_index, index_ctype = static_assets['index.html']
  initial_bounds = merged_meta.get('initial_bounds')
  if initial_bounds is not None:
    bootstrap = (
        '<script>window.__EXPLORER_INITIAL_BOUNDS__ = '
        f'{json.dumps(initial_bounds)};</script>\n</head>'
    ).encode('utf-8')
    served_index = raw_index.replace(b'</head>', bootstrap, 1)
  else:
    served_index = raw_index

  class ExplorerHandler(server.BaseHTTPRequestHandler):
    """HTTP handler for Leaflet UI, XYZ tiles, thumbnails, and JSON APIs."""

    def log_message(self, format: str, *args: object) -> None:  # pylint: disable=redefined-builtin
      logger.debug('HTTP %s: ' + format, self.address_string(), *args)

    def _send_bytes(
        self, payload: bytes, content_type: str, cache_max_age: int = 0
    ) -> None:
      try:
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        if cache_max_age > 0:
          self.send_header('Cache-Control', f'public, max-age={cache_max_age}')
        else:
          self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(payload)
      except (BrokenPipeError, ConnectionResetError):
        pass

    def do_GET(self) -> None:  # pylint: disable=invalid-name
      parsed = urllib.parse.urlparse(self.path)
      path = posixpath.normpath(parsed.path)

      if path in ('/', '/index.html'):
        self._send_bytes(served_index, index_ctype)
        return
      if path == '/api/config':
        self._send_bytes(meta_bytes, 'application/json; charset=utf-8')
        return
      if path == '/api/report':
        report_path = os.path.join(output_dir, 'discovery_report.json')
        if not os.path.isfile(report_path):
          self.send_error(404, 'discovery_report.json not found')
          return
        with open(report_path, 'rb') as f:
          self._send_bytes(f.read(), 'application/json; charset=utf-8')
        return
      if path == '/api/targets.geojson':
        gj_path = os.path.join(output_dir, 'targets.geojson')
        if not os.path.isfile(gj_path):
          self.send_error(404, 'targets.geojson not found')
          return
        with open(gj_path, 'rb') as f:
          self._send_bytes(f.read(), 'application/geo+json; charset=utf-8')
        return
      if path == '/api/boundaries':
        b_path = os.path.join(output_dir, 'boundaries.geojson')
        if not os.path.isfile(b_path):
          self._send_bytes(
              b'{"type":"FeatureCollection","features":[]}',
              'application/geo+json; charset=utf-8',
          )
          return
        with open(b_path, 'rb') as f:
          self._send_bytes(f.read(), 'application/geo+json; charset=utf-8')
        return
      if path.startswith('/thumbnails/'):
        fname = os.path.basename(path)
        thumb_path = os.path.join(output_dir, 'thumbnails', fname)
        if not os.path.isfile(thumb_path):
          self.send_error(404, 'Thumbnail not found')
          return
        with open(thumb_path, 'rb') as f:
          self._send_bytes(f.read(), 'image/png', cache_max_age=600)
        return
      if path.startswith('/tiles/'):
        parts = path.strip('/').split('/')
        if len(parts) == 5 and parts[4].endswith('.png'):
          _, layer, z_s, x_s, y_png = parts
          try:
            z, x, y = int(z_s), int(x_s), int(y_png[:-4])
          except ValueError:
            self.send_error(400, 'Invalid tile coordinates')
            return
          png = tile_store.render_tile(layer, z, x, y)
          self._send_bytes(png, 'image/png', cache_max_age=3600)
          return
      self.send_error(404, f'Unknown route: {path}')

  return ExplorerHandler


def serve_explorer(
    output_dir: str,
    host: str = '0.0.0.0',
    port: int = 8765,
    region_config: RegionConfig | None = None,
) -> None:
  """Starts the threaded HTTP explorer server until interrupted."""
  static_assets = load_static_assets()
  tile_store = RasterTileStore(output_dir)
  region_meta: dict[str, Any] = (
      dict(region_metadata_dict(region_config))
      if region_config is not None
      else {}
  )
  inferred_bounds = infer_initial_bounds(
      output_dir, tile_store=tile_store, region_config=region_config
  )
  if inferred_bounds is not None:
    region_meta['initial_bounds'] = inferred_bounds
  handler_cls = make_explorer_handler(
      output_dir, tile_store, static_assets, region_meta=region_meta
  )
  httpd = server.ThreadingHTTPServer((host, port), handler_cls)
  hostname = socket.getfqdn()
  logger.info('Mineral Discovery Explorer live at http://%s:%d', hostname, port)
  print(f'EXPLORER_URL=http://{hostname}:{port}', flush=True)
  try:
    httpd.serve_forever()
  finally:
    httpd.server_close()
