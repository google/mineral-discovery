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

"""Global WGS 84 bounding boxes, geodesic distances, and UTM projection math."""

import dataclasses
import math

import numpy as np

_WGS84_A_M = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)
_UTM_K0 = 0.9996
_EARTH_RADIUS_KM = 6371.0088


@dataclasses.dataclass(frozen=True)
class GeoBBox:
  """Axis-aligned geographic bounding box in WGS 84 (EPSG:4326) degrees."""

  lon_min: float
  lat_min: float
  lon_max: float
  lat_max: float

  def as_tuple(self) -> tuple[float, float, float, float]:
    """Returns (lon_min, lat_min, lon_max, lat_max)."""
    return (self.lon_min, self.lat_min, self.lon_max, self.lat_max)

  @property
  def center_lon(self) -> float:
    return 0.5 * (self.lon_min + self.lon_max)

  @property
  def center_lat(self) -> float:
    return 0.5 * (self.lat_min + self.lat_max)

  def contains(self, lon: float, lat: float) -> bool:
    return (
        self.lon_min <= lon <= self.lon_max
        and self.lat_min <= lat <= self.lat_max
    )

  def area_km2(self) -> float:
    """Returns approximate ground area of the bounding box in km^2."""
    lat_km = (self.lat_max - self.lat_min) * 111.132
    lon_km = (
        (self.lon_max - self.lon_min)
        * 111.320
        * math.cos(math.radians(self.center_lat))
    )
    return max(0.0, lat_km * lon_km)


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
  """Returns great-circle geodesic distance in km between two WGS 84 points."""
  phi1 = math.radians(lat1)
  phi2 = math.radians(lat2)
  dphi = math.radians(lat2 - lat1)
  dlam = math.radians(lon2 - lon1)
  sin_dphi = math.sin(0.5 * dphi)
  sin_dlam = math.sin(0.5 * dlam)
  a_val = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * (
      sin_dlam * sin_dlam
  )
  return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a_val)))


def utm_epsg_for_point(lon: float, lat: float) -> int:
  """Returns the standard WGS 84 UTM EPSG code (326xx or 327xx) for (lon, lat)."""
  zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
  return (32600 if lat >= 0.0 else 32700) + zone


def utm_zone_from_epsg(epsg_code: int) -> tuple[int, bool]:
  """Extracts (utm_zone, is_northern) from an EPSG:326xx or EPSG:327xx code."""
  if 32601 <= epsg_code <= 32660:
    return (epsg_code - 32600, True)
  if 32701 <= epsg_code <= 32760:
    return (epsg_code - 32700, False)
  raise ValueError(f'Unsupported UTM EPSG code: {epsg_code}')


def latlon_to_utm(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    zone: int,
    northern: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
  """Projects WGS 84 (lon, lat) degree arrays into UTM (easting, northing) m.

  Uses standard Transverse Mercator ellipsoid series (Snyder 1987) accurate to
  sub-millimeter precision within +/- 6 degrees of the zone central meridian.
  """
  lon0_rad = math.radians((zone - 1) * 6 - 180 + 3)
  lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
  lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))

  sin_lat = np.sin(lat)
  cos_lat = np.cos(lat)
  tan_lat = np.tan(lat)

  n_radius = _WGS84_A_M / np.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
  t_sq = tan_lat * tan_lat
  c_term = _WGS84_EP2 * cos_lat * cos_lat
  a_term = cos_lat * (lon - lon0_rad)

  e2 = _WGS84_E2
  e4 = e2 * e2
  e6 = e4 * e2
  m_arc = _WGS84_A_M * (
      (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
      - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0)
      * np.sin(2.0 * lat)
      + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat)
      - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat)
  )

  a2 = a_term * a_term
  a3 = a2 * a_term
  a4 = a2 * a2
  a5 = a4 * a_term
  a6 = a4 * a2

  easting = 500000.0 + _UTM_K0 * n_radius * (
      a_term
      + (1.0 - t_sq + c_term) * a3 / 6.0
      + (5.0 - 18.0 * t_sq + t_sq * t_sq + 72.0 * c_term - 58.0 * _WGS84_EP2)
      * a5
      / 120.0
  )

  northing = _UTM_K0 * (
      m_arc
      + n_radius
      * tan_lat
      * (
          a2 / 2.0
          + (5.0 - t_sq + 9.0 * c_term + 4.0 * c_term * c_term) * a4 / 24.0
          + (
              61.0
              - 58.0 * t_sq
              + t_sq * t_sq
              + 600.0 * c_term
              - 330.0 * _WGS84_EP2
          )
          * a6
          / 720.0
      )
  )
  if not northern:
    northing = northing + 10000000.0
  return easting, northing


def utm_to_latlon(
    easting_m: np.ndarray,
    northing_m: np.ndarray,
    zone: int,
    northern: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
  """Inverse-projects UTM (easting, northing) m arrays to WGS 84 (lon, lat)."""
  x_val = np.asarray(easting_m, dtype=np.float64) - 500000.0
  y_val = np.asarray(northing_m, dtype=np.float64)
  if not northern:
    y_val = y_val - 10000000.0

  e2 = _WGS84_E2
  e4 = e2 * e2
  e6 = e4 * e2
  e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))

  m_arc = y_val / _UTM_K0
  mu = m_arc / (
      _WGS84_A_M * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0)
  )
  phi1 = (
      mu
      + (3.0 * e1 / 2.0 - 27.0 * (e1**3) / 32.0) * np.sin(2.0 * mu)
      + (21.0 * (e1**2) / 16.0 - 55.0 * (e1**4) / 32.0) * np.sin(4.0 * mu)
      + (151.0 * (e1**3) / 96.0) * np.sin(6.0 * mu)
      + (1097.0 * (e1**4) / 512.0) * np.sin(8.0 * mu)
  )

  sin_phi1 = np.sin(phi1)
  cos_phi1 = np.cos(phi1)
  tan_phi1 = np.tan(phi1)

  n1 = _WGS84_A_M / np.sqrt(1.0 - e2 * sin_phi1 * sin_phi1)
  t1 = tan_phi1 * tan_phi1
  c1 = _WGS84_EP2 * cos_phi1 * cos_phi1
  r1 = _WGS84_A_M * (1.0 - e2) / ((1.0 - e2 * sin_phi1 * sin_phi1) ** 1.5)
  d_val = x_val / (n1 * _UTM_K0)

  d2 = d_val * d_val
  d3 = d2 * d_val
  d4 = d2 * d2
  d5 = d4 * d_val
  d6 = d4 * d2

  lat_rad = phi1 - (n1 * tan_phi1 / r1) * (
      d2 / 2.0
      - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * _WGS84_EP2)
      * d4
      / 24.0
      + (
          61.0
          + 90.0 * t1
          + 298.0 * c1
          + 45.0 * t1 * t1
          - 252.0 * _WGS84_EP2
          - 3.0 * c1 * c1
      )
      * d6
      / 720.0
  )

  lon0_rad = math.radians((zone - 1) * 6 - 180 + 3)
  lon_rad = (
      lon0_rad
      + (
          d_val
          - (1.0 + 2.0 * t1 + c1) * d3 / 6.0
          + (
              5.0
              - 2.0 * c1
              + 28.0 * t1
              - 3.0 * c1 * c1
              + 8.0 * _WGS84_EP2
              + 24.0 * t1 * t1
          )
          * d5
          / 120.0
      )
      / cos_phi1
  )

  return np.rad2deg(lon_rad), np.rad2deg(lat_rad)


def make_wgs84_grid(
    bbox: GeoBBox,
    pixel_size_m: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
  """Builds 2D (lon, lat) pixel-center grids covering bbox at pixel_size_m."""
  dlat = pixel_size_m / 111132.0
  cos_lat = max(0.05, abs(math.cos(math.radians(bbox.center_lat))))
  dlon = pixel_size_m / (111320.0 * cos_lat)
  width = max(4, int(round((bbox.lon_max - bbox.lon_min) / dlon)))
  height = max(4, int(round((bbox.lat_max - bbox.lat_min) / dlat)))
  lons = np.linspace(
      bbox.lon_min + 0.5 * dlon, bbox.lon_max - 0.5 * dlon, width
  )
  lats = np.linspace(
      bbox.lat_max - 0.5 * dlat, bbox.lat_min + 0.5 * dlat, height
  )
  lon_grid, lat_grid = np.meshgrid(lons, lats)
  return lon_grid, lat_grid, dlon, dlat


def bbox_around_point(lon: float, lat: float, half_width_km: float) -> GeoBBox:
  """Constructs a square geographic bounding box centered on (lon, lat)."""
  dlat = half_width_km / 111.132
  cos_lat = max(0.05, abs(math.cos(math.radians(lat))))
  dlon = half_width_km / (111.320 * cos_lat)
  return GeoBBox(
      lon_min=lon - dlon,
      lat_min=lat - dlat,
      lon_max=lon + dlon,
      lat_max=lat + dlat,
  )
