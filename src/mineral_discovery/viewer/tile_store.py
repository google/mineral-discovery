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

"""On-the-fly Web Mercator XYZ RGBA prospectivity tile renderer."""

import functools
import io
import logging
import math
import os

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

TILE_SIZE = 256
SUPPORTED_LAYERS = (
    'pegmatite',
    'hydrothermal',
    'bare_rock',
    'sar_structural',
    'mg_carbonate',
    'stratiform_iron',
)


def tile_to_lon_lat_grids(
    z: int, x: int, y: int, size: int = TILE_SIZE
) -> tuple[np.ndarray, np.ndarray]:
  """Maps a Web Mercator XYZ tile to 2D WGS 84 (lon, lat) pixel-center grids."""
  n_tiles = float(1 << z)
  px = (np.arange(size, dtype=np.float64) + 0.5) / size
  lons = ((x + px) / n_tiles) * 360.0 - 180.0
  merc_y = math.pi * (1.0 - 2.0 * (y + px) / n_tiles)
  lats = np.rad2deg(np.arctan(np.sinh(merc_y)))
  return np.meshgrid(lons, lats)


def colorize_layer(
    layer: str, vals: np.ndarray, valid: np.ndarray
) -> np.ndarray:
  """Converts a [0, 1] prospectivity or bare-rock raster tile into RGBA uint8."""
  rgba = np.zeros((*vals.shape, 4), dtype=np.uint8)
  if not np.any(valid):
    return rgba
  v = np.clip(vals, 0.0, 1.0)
  if layer == 'bare_rock':
    rgba[valid & (v > 0.5)] = np.array([45, 212, 191, 75], dtype=np.uint8)
    return rgba
  if layer == 'sar_structural':
    active_s = valid & (v >= 0.45)
    if not np.any(active_s):
      return rgba
    ts = np.clip((v[active_s] - 0.45) / 0.55, 0.0, 1.0)
    rgba[active_s, 0] = np.clip(18.0 + 70.0 * np.power(ts, 1.4), 0, 255).astype(
        np.uint8
    )
    rgba[active_s, 1] = np.clip(140.0 + 115.0 * ts, 0, 255).astype(np.uint8)
    rgba[active_s, 2] = np.clip(210.0 + 45.0 * ts, 0, 255).astype(np.uint8)
    rgba[active_s, 3] = np.clip(
        35.0 + 175.0 * np.power(ts, 1.1), 0, 215
    ).astype(np.uint8)
    return rgba

  active = valid & (v >= 0.45)
  if not np.any(active):
    return rgba
  t = np.clip((v[active] - 0.45) / 0.55, 0.0, 1.0)
  if layer == 'pegmatite':
    r = np.clip(110.0 + 145.0 * np.power(t, 0.7), 0, 255)
    g = np.clip(20.0 + 205.0 * np.power(t, 1.8), 0, 255)
    b = np.clip(210.0 - 130.0 * np.power(t, 1.3), 0, 255)
  elif layer == 'mg_carbonate':
    r = np.clip(15.0 + 140.0 * np.power(t, 1.6), 0, 255)
    g = np.clip(160.0 + 95.0 * np.power(t, 0.7), 0, 255)
    b = np.clip(145.0 + 85.0 * np.power(t, 1.1), 0, 255)
  elif layer == 'stratiform_iron':
    r = np.clip(150.0 + 105.0 * np.power(t, 0.6), 0, 255)
    g = np.clip(18.0 + 75.0 * np.power(t, 1.7), 0, 255)
    b = np.clip(24.0 + 40.0 * np.power(t, 1.8), 0, 255)
  else:
    r = np.clip(190.0 + 65.0 * t, 0, 255)
    g = np.clip(55.0 + 155.0 * np.power(t, 1.3), 0, 255)
    b = np.clip(20.0 + 35.0 * np.power(t, 2.0), 0, 255)
  a = np.clip(45.0 + 195.0 * np.power(t, 0.9), 0, 240)
  rgba[active, 0] = r.astype(np.uint8)
  rgba[active, 1] = g.astype(np.uint8)
  rgba[active, 2] = b.astype(np.uint8)
  rgba[active, 3] = a.astype(np.uint8)
  return rgba


class RasterTileStore:
  """In-memory corridor raster repository for fast XYZ PNG tile rendering."""

  def __init__(self, output_dir: str) -> None:
    self._output_dir = output_dir
    self._rasters: list[dict[str, object]] = []
    rasters_dir = os.path.join(output_dir, 'rasters')
    if os.path.isdir(rasters_dir):
      for fname in sorted(os.listdir(rasters_dir)):
        if not fname.endswith('.npz'):
          continue
        path = os.path.join(rasters_dir, fname)
        with np.load(path) as loaded:
          bbox = tuple(float(x) for x in loaded['bbox'])
          entry: dict[str, object] = {
              'bbox': bbox,
              'pegmatite': loaded['pegmatite_score'].astype(np.float32),
              'hydrothermal': loaded['hydrothermal_score'].astype(np.float32),
              'bare_rock': loaded['bare_rock_mask'].astype(np.float32),
          }
          if 'sar_structural_score' in loaded:
            entry['sar_structural'] = loaded['sar_structural_score'].astype(
                np.float32
            )
          if 'mg_carbonate_score' in loaded:
            entry['mg_carbonate'] = loaded['mg_carbonate_score'].astype(
                np.float32
            )
          if 'stratiform_iron_score' in loaded:
            entry['stratiform_iron'] = loaded['stratiform_iron_score'].astype(
                np.float32
            )
          self._rasters.append(entry)
    logger.info(
        'Loaded %d corridor raster grids for tile serving.', len(self._rasters)
    )
    self._blank_png = self._encode_png(
        np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    )

  def available_layers(self) -> list[str]:
    """Returns supported layer IDs present in at least one loaded raster."""
    return [
        layer
        for layer in SUPPORTED_LAYERS
        if any(layer in entry for entry in self._rasters)
    ]

  def bounds_wgs84(self) -> tuple[float, float, float, float] | None:
    """Returns union (lon_min, lat_min, lon_max, lat_max) of loaded rasters."""
    if not self._rasters:
      return None
    bboxes = [entry['bbox'] for entry in self._rasters]
    return (
        min(float(b[0]) for b in bboxes),  # type: ignore[index]
        min(float(b[1]) for b in bboxes),  # type: ignore[index]
        max(float(b[2]) for b in bboxes),  # type: ignore[index]
        max(float(b[3]) for b in bboxes),  # type: ignore[index]
    )

  def _encode_png(self, rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode='RGBA').save(buf, format='PNG', compress_level=1)
    return buf.getvalue()

  @functools.lru_cache(maxsize=2048)
  def render_tile(self, layer: str, z: int, x: int, y: int) -> bytes:
    """Renders a 256x256 RGBA PNG XYZ tile for a prospectivity or SAR layer."""
    if layer not in SUPPORTED_LAYERS:
      return self._blank_png
    lon_grid, lat_grid = tile_to_lon_lat_grids(z, x, y)
    t_lon_min = float(lon_grid[0, 0])
    t_lon_max = float(lon_grid[0, -1])
    t_lat_min = float(lat_grid[-1, 0])
    t_lat_max = float(lat_grid[0, 0])

    merged = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)
    valid = np.zeros((TILE_SIZE, TILE_SIZE), dtype=bool)
    any_hit = False

    for entry in self._rasters:
      if layer not in entry:
        continue
      b_lon_min, b_lat_min, b_lon_max, b_lat_max = entry['bbox']  # type: ignore[misc]
      if (
          t_lon_max < b_lon_min
          or t_lon_min > b_lon_max
          or t_lat_max < b_lat_min
          or t_lat_min > b_lat_max
      ):
        continue
      arr: np.ndarray = entry[layer]  # type: ignore[assignment]
      h, w = arr.shape
      col = (lon_grid - b_lon_min) / max(b_lon_max - b_lon_min, 1e-9) * (w - 1)
      row = (b_lat_max - lat_grid) / max(b_lat_max - b_lat_min, 1e-9) * (h - 1)
      inside = (col >= 0) & (col <= w - 1) & (row >= 0) & (row <= h - 1)
      if not np.any(inside):
        continue
      any_hit = True
      ri = np.rint(row[inside]).astype(np.int32)
      ci = np.rint(col[inside]).astype(np.int32)
      sampled = arr[ri, ci]
      merged[inside] = np.maximum(
          merged[inside], np.nan_to_num(sampled, nan=0.0)
      )
      valid[inside] = True

    if not any_hit:
      return self._blank_png
    return self._encode_png(colorize_layer(layer, merged, valid))
