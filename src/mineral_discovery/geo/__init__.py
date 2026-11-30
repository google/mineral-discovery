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

"""Geospatial grid projection, vector boundaries, and COG reading utilities."""

from mineral_discovery.geo.boundaries import BoundaryClassification
from mineral_discovery.geo.boundaries import build_polygon_shape
from mineral_discovery.geo.boundaries import extract_rings_from_geojson_geometry
from mineral_discovery.geo.boundaries import grid_in_shape
from mineral_discovery.geo.boundaries import load_or_fetch_boundaries
from mineral_discovery.geo.boundaries import point_in_shape
from mineral_discovery.geo.boundaries import PolygonShape
from mineral_discovery.geo.boundaries import refresh_report_boundaries
from mineral_discovery.geo.boundaries import RegionBoundaryIndex
from mineral_discovery.geo.cog import GeoTransformInfo
from mineral_discovery.geo.cog import HttpRangeFile
from mineral_discovery.geo.cog import read_cog_window
from mineral_discovery.geo.grid import bbox_around_point
from mineral_discovery.geo.grid import GeoBBox
from mineral_discovery.geo.grid import haversine_km
from mineral_discovery.geo.grid import latlon_to_utm
from mineral_discovery.geo.grid import make_wgs84_grid
from mineral_discovery.geo.grid import utm_epsg_for_point
from mineral_discovery.geo.grid import utm_to_latlon
from mineral_discovery.geo.grid import utm_zone_from_epsg

__all__ = [
    'BoundaryClassification',
    'GeoBBox',
    'GeoTransformInfo',
    'HttpRangeFile',
    'PolygonShape',
    'RegionBoundaryIndex',
    'bbox_around_point',
    'build_polygon_shape',
    'extract_rings_from_geojson_geometry',
    'grid_in_shape',
    'haversine_km',
    'latlon_to_utm',
    'load_or_fetch_boundaries',
    'make_wgs84_grid',
    'point_in_shape',
    'read_cog_window',
    'refresh_report_boundaries',
    'utm_epsg_for_point',
    'utm_to_latlon',
    'utm_zone_from_epsg',
]
