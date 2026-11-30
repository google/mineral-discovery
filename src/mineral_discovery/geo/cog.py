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

"""Cloud-Optimized GeoTIFF (COG) windowed reader over HTTP Range or local disk.

Reads only the compressed tiles intersecting a requested WGS 84 grid using
tifffile and HTTP Range requests, avoiding full-scene downloads and heavy
native GDAL dependencies. Supports single-band and multi-band tiled/striped
GeoTIFFs in EPSG:4326 and WGS 84 UTM projections worldwide.
"""

from collections.abc import Sequence
import dataclasses
import io
import math
import os
import threading
import time
from typing import Any

from mineral_discovery.geo import grid
import numpy as np
import requests
from scipy import ndimage
import tifffile

_HEADER_BLOCK_BYTES = 65536
_HTTP_TIMEOUT_S = 45.0
_HTTP_MAX_ATTEMPTS = 4


@dataclasses.dataclass(frozen=True)
class GeoTransformInfo:
  """Affine transform and CRS metadata for a GeoTIFF raster."""

  epsg: int
  width: int
  height: int
  x_origin: float
  y_origin: float
  pixel_width: float
  pixel_height: float


class HttpRangeFile(io.RawIOBase):
  """Seekable read-only file-like stream backed by HTTP Range requests."""

  def __init__(
      self,
      url: str,
      session: requests.Session | None = None,
      block_size: int = _HEADER_BLOCK_BYTES,
  ) -> None:
    super().__init__()
    self._url = url
    self._session = session or requests.Session()
    self._block_size = block_size
    self._pos = 0
    self._size = 0
    self._blocks: dict[int, bytes] = {}
    self._lock = threading.Lock()
    self._prefetch_initial()

  def _get_range(self, start: int, end: int) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(_HTTP_MAX_ATTEMPTS):
      try:
        resp = self._session.get(
            self._url,
            headers={'Range': f'bytes={start}-{end}'},
            timeout=_HTTP_TIMEOUT_S,
        )
        resp.raise_for_status()
        return resp
      except requests.RequestException as err:
        last_err = err
        if attempt + 1 < _HTTP_MAX_ATTEMPTS:
          time.sleep(0.35 * (2**attempt))
    assert last_err is not None
    raise last_err

  def _prefetch_initial(self) -> None:
    resp = self._get_range(0, self._block_size - 1)
    data = resp.content
    content_range = resp.headers.get('Content-Range', '')
    if '/' in content_range:
      total_str = content_range.rsplit('/', 1)[-1].strip()
      self._size = int(total_str) if total_str.isdigit() else len(data)
    else:
      self._size = int(resp.headers.get('Content-Length', len(data)))
    self._blocks[0] = data

  def readable(self) -> bool:
    return True

  def seekable(self) -> bool:
    return True

  def tell(self) -> int:
    return self._pos

  def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
    if whence == io.SEEK_SET:
      new_pos = offset
    elif whence == io.SEEK_CUR:
      new_pos = self._pos + offset
    elif whence == io.SEEK_END:
      new_pos = self._size + offset
    else:
      raise ValueError(f'Unsupported whence: {whence}')
    if new_pos < 0:
      raise ValueError(f'Negative seek position: {new_pos}')
    self._pos = new_pos
    return self._pos

  def read_exact_range(self, offset: int, length: int) -> bytes:
    """Reads an exact byte range directly without fragmenting into blocks."""
    if length <= 0 or offset >= self._size:
      return b''
    end = min(self._size - 1, offset + length - 1)
    if end < len(self._blocks.get(0, b'')):
      return self._blocks[0][offset : end + 1]
    return self._get_range(offset, end).content

  def readinto(self, buffer: Any) -> int:
    n_req = len(buffer)
    if n_req == 0 or self._pos >= self._size:
      return 0
    end_pos = min(self._size, self._pos + n_req)
    remaining = end_pos - self._pos
    chunks: list[bytes] = []
    cursor = self._pos
    while remaining > 0:
      blk_idx = cursor // self._block_size
      blk_off = cursor % self._block_size
      blk = self._get_block(blk_idx)
      if not blk:
        break
      take = min(remaining, len(blk) - blk_off)
      if take <= 0:
        break
      chunks.append(blk[blk_off : blk_off + take])
      cursor += take
      remaining -= take
    out = b''.join(chunks)
    buffer[: len(out)] = out
    self._pos += len(out)
    return len(out)

  def _get_block(self, blk_idx: int) -> bytes:
    with self._lock:
      cached = self._blocks.get(blk_idx)
      if cached is not None:
        return cached
    start = blk_idx * self._block_size
    if start >= self._size:
      return b''
    end = min(self._size - 1, start + self._block_size - 1)
    data = self._get_range(start, end).content
    with self._lock:
      self._blocks[blk_idx] = data
    return data


def _extract_geotransform(
    tif: tifffile.TiffFile,
    stac_epsg: int | None,
    stac_transform: Sequence[float] | None,
) -> GeoTransformInfo:
  """Resolves CRS and affine transform from STAC metadata or GeoTIFF tags."""
  first = tif.pages.first
  height, width = first.imagelength, first.imagewidth

  if (
      stac_epsg is not None
      and stac_transform is not None
      and len(stac_transform) >= 6
  ):
    return GeoTransformInfo(
        epsg=int(stac_epsg),
        width=width,
        height=height,
        pixel_width=float(stac_transform[0]),
        x_origin=float(stac_transform[2]),
        pixel_height=float(stac_transform[4]),
        y_origin=float(stac_transform[5]),
    )

  meta = tif.geotiff_metadata or {}
  epsg = stac_epsg
  if epsg is None:
    proj_cs = meta.get('ProjectedCSTypeGeoKey')
    geo_cs = meta.get('GeographicTypeGeoKey')
    if proj_cs is not None:
      epsg = int(proj_cs)
    elif geo_cs is not None:
      epsg = int(geo_cs)
    else:
      epsg = 4326

  scale = meta.get('ModelPixelScale')
  tiepoint = meta.get('ModelTiepoint')
  if scale is not None and tiepoint is not None and len(tiepoint) >= 6:
    px_w = float(scale[0])
    px_h = -abs(float(scale[1]))
    x0 = float(tiepoint[3]) - float(tiepoint[0]) * px_w
    y0 = float(tiepoint[4]) - float(tiepoint[1]) * px_h
    return GeoTransformInfo(
        epsg=int(epsg),
        width=width,
        height=height,
        x_origin=x0,
        y_origin=y0,
        pixel_width=px_w,
        pixel_height=px_h,
    )

  transform = meta.get('ModelTransformation')
  if transform is not None:
    mat = np.asarray(transform, dtype=np.float64)
    return GeoTransformInfo(
        epsg=int(epsg),
        width=width,
        height=height,
        x_origin=float(mat[0, 3]),
        y_origin=float(mat[1, 3]),
        pixel_width=float(mat[0, 0]),
        pixel_height=float(mat[1, 1]),
    )
  raise ValueError('GeoTIFF is missing spatial geotransform tags.')


def _select_overview_page(
    tif: tifffile.TiffFile,
    geo: GeoTransformInfo,
    desired_pixel_size_m: float,
) -> tuple[Any, float, float]:
  """Selects the coarsest overview whose GSD <= 1.25 * desired_pixel_size_m."""
  candidates: list[Any] = [tif.pages.first]
  if tif.pages.first.subifds:
    for sub in tif.pages.first.subpages or ():
      candidates.append(sub)
  for page in list(tif.pages)[1:]:
    if (
        page.imagewidth < tif.pages.first.imagewidth
        and page.imagelength < tif.pages.first.imagelength
        and page.samplesperpixel == tif.pages.first.samplesperpixel
    ):
      candidates.append(page)

  native_gsd_m = (
      abs(geo.pixel_width) * 100000.0
      if geo.epsg == 4326
      else abs(geo.pixel_width)
  )
  chosen = candidates[0]
  for page in candidates:
    ratio = geo.width / max(page.imagewidth, 1)
    page_gsd_m = native_gsd_m * ratio
    if page_gsd_m <= desired_pixel_size_m * 1.25:
      if page.imagewidth < chosen.imagewidth:
        chosen = page
  scale_x = geo.width / max(chosen.imagewidth, 1)
  scale_y = geo.height / max(chosen.imagelength, 1)
  return chosen, scale_x, scale_y


def _read_page_subwindow(
    page: Any,
    raw_stream: Any,
    row_min: int,
    row_max: int,
    col_min: int,
    col_max: int,
) -> np.ndarray:
  """Reads only intersecting TIFF tiles/strips into a (C, H, W) array."""
  win_h = row_max - row_min
  win_w = col_max - col_min
  n_bands = int(page.samplesperpixel)
  buf = np.zeros((n_bands, win_h, win_w), dtype=page.dtype)

  offsets = page.dataoffsets
  bytecounts = page.databytecounts
  decode_fn = page.decode
  jpegtables = page.jpegtables
  page_h = int(page.imagelength)
  page_w = int(page.imagewidth)

  if page.is_tiled:
    tile_h = int(page.tilelength)
    tile_w = int(page.tilewidth)
    tiles_across = math.ceil(page_w / tile_w)
    tiles_down = math.ceil(page_h / tile_h)
    separate = int(page.planarconfig) == 2
    t_r0 = max(0, row_min // tile_h)
    t_r1 = min(tiles_down - 1, (row_max - 1) // tile_h)
    t_c0 = max(0, col_min // tile_w)
    t_c1 = min(tiles_across - 1, (col_max - 1) // tile_w)
    planes = range(n_bands) if separate else (0,)
    indices_to_read: list[int] = []
    for plane in planes:
      base = plane * tiles_down * tiles_across
      for tr in range(t_r0, t_r1 + 1):
        for tc in range(t_c0, t_c1 + 1):
          indices_to_read.append(base + tr * tiles_across + tc)
  else:
    rows_per_strip = int(page.rowsperstrip)
    strips_per_plane = math.ceil(page_h / rows_per_strip)
    separate = int(page.planarconfig) == 2
    s0 = max(0, row_min // rows_per_strip)
    s1 = min(strips_per_plane - 1, (row_max - 1) // rows_per_strip)
    planes = range(n_bands) if separate else (0,)
    indices_to_read = []
    for plane in planes:
      base = plane * strips_per_plane
      for si in range(s0, s1 + 1):
        indices_to_read.append(base + si)

  for seg_idx in indices_to_read:
    if seg_idx >= len(offsets):
      continue
    off = int(offsets[seg_idx])
    cnt = int(bytecounts[seg_idx])
    if off == 0 or cnt == 0:
      continue
    if isinstance(raw_stream, HttpRangeFile):
      raw_bytes = raw_stream.read_exact_range(off, cnt)
    else:
      raw_stream.seek(off)
      raw_bytes = raw_stream.read(cnt)
    segment, indices, shape = decode_fn(
        raw_bytes, seg_idx, jpegtables=jpegtables
    )
    if segment is None:
      continue
    sep_sample, _, seg_y, seg_x, _ = indices
    _, seg_h, seg_w, contig_c = shape
    arr = segment.reshape((seg_h, seg_w, contig_c))

    y0 = max(row_min, seg_y)
    y1 = min(row_max, seg_y + seg_h)
    x0 = max(col_min, seg_x)
    x1 = min(col_max, seg_x + seg_w)
    if y0 >= y1 or x0 >= x1:
      continue
    sy0, sy1 = y0 - seg_y, y1 - seg_y
    sx0, sx1 = x0 - seg_x, x1 - seg_x
    dy0, dy1 = y0 - row_min, y1 - row_min
    dx0, dx1 = x0 - col_min, x1 - col_min
    if contig_c > 1:
      for b_idx in range(min(contig_c, n_bands)):
        buf[b_idx, dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1, b_idx]
    else:
      buf[sep_sample, dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1, 0]

  return buf


def read_cog_window(
    source: str,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    desired_pixel_size_m: float,
    stac_epsg: int | None = None,
    stac_transform: Sequence[float] | None = None,
    nodata: float | None = 0.0,
    scale: float = 1.0,
    offset: float = 0.0,
    nearest: bool = False,
    session: requests.Session | None = None,
) -> np.ndarray:
  """Reads and reprojects a COG window onto a target WGS 84 (lon, lat) grid."""
  is_http = source.startswith('http://') or source.startswith('https://')
  if is_http:
    stream: Any = HttpRangeFile(source, session=session)
  else:
    if not os.path.isfile(source):
      raise FileNotFoundError(f'GeoTIFF not found: {source}')
    stream = open(source, 'rb')

  try:
    with tifffile.TiffFile(stream) as tif:
      geo = _extract_geotransform(tif, stac_epsg, stac_transform)
      page, ov_scale_x, ov_scale_y = _select_overview_page(
          tif, geo, desired_pixel_size_m
      )

      if geo.epsg == 4326:
        native_x = lon_grid
        native_y = lat_grid
      else:
        zone, northern = grid.utm_zone_from_epsg(geo.epsg)
        native_x, native_y = grid.latlon_to_utm(
            lon_grid, lat_grid, zone=zone, northern=northern
        )

      px_w = geo.pixel_width * ov_scale_x
      px_h = geo.pixel_height * ov_scale_y
      col_f = (native_x - geo.x_origin) / px_w - 0.5
      row_f = (native_y - geo.y_origin) / px_h - 0.5

      page_h = int(page.imagelength)
      page_w = int(page.imagewidth)
      n_bands = int(page.samplesperpixel)

      r_min = max(0, int(math.floor(float(np.min(row_f)))) - 2)
      r_max = min(page_h, int(math.ceil(float(np.max(row_f)))) + 3)
      c_min = max(0, int(math.floor(float(np.min(col_f)))) - 2)
      c_max = min(page_w, int(math.ceil(float(np.max(col_f)))) + 3)

      out_shape = (
          (lon_grid.shape[0], lon_grid.shape[1])
          if n_bands == 1
          else (n_bands, lon_grid.shape[0], lon_grid.shape[1])
      )
      if r_min >= r_max or c_min >= c_max:
        return np.full(out_shape, np.nan, dtype=np.float32)

      sub = _read_page_subwindow(page, stream, r_min, r_max, c_min, c_max)
  finally:
    stream.close()

  coords = np.array([row_f - r_min, col_f - c_min], dtype=np.float64)
  in_bounds = (
      (row_f >= r_min)
      & (row_f <= r_max - 1)
      & (col_f >= c_min)
      & (col_f <= c_max - 1)
  )

  out_bands = np.full(
      (n_bands, lon_grid.shape[0], lon_grid.shape[1]), np.nan, dtype=np.float32
  )
  for b_idx in range(n_bands):
    band_raw = sub[b_idx].astype(np.float64)
    if nodata is not None:
      valid = np.isfinite(band_raw) & (band_raw != nodata)
    else:
      valid = np.isfinite(band_raw)

    if nearest:
      sampled = ndimage.map_coordinates(
          band_raw, coords, order=0, mode='constant', cval=np.nan
      )
      valid_s = ndimage.map_coordinates(
          valid.astype(np.float64), coords, order=0, mode='constant', cval=0.0
      )
      band_out = np.where(
          in_bounds & (valid_s > 0.5), sampled * scale + offset, np.nan
      )
    else:
      clean = np.where(valid, band_raw, 0.0)
      num = ndimage.map_coordinates(
          clean, coords, order=1, mode='constant', cval=0.0
      )
      den = ndimage.map_coordinates(
          valid.astype(np.float64), coords, order=1, mode='constant', cval=0.0
      )
      band_out = np.where(
          in_bounds & (den > 0.75),
          (num / np.maximum(den, 1e-6)) * scale + offset,
          np.nan,
      )
    out_bands[b_idx] = band_out.astype(np.float32)

  return out_bands[0] if n_bands == 1 else out_bands
