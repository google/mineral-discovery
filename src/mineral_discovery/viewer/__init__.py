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

"""Interactive Leaflet map explorer server and XYZ RGBA tile renderer."""

from mineral_discovery.viewer.server import make_explorer_handler
from mineral_discovery.viewer.server import serve_explorer
from mineral_discovery.viewer.tile_store import colorize_layer
from mineral_discovery.viewer.tile_store import RasterTileStore
from mineral_discovery.viewer.tile_store import tile_to_lon_lat_grids

__all__ = [
    'RasterTileStore',
    'colorize_layer',
    'make_explorer_handler',
    'serve_explorer',
    'tile_to_lon_lat_grids',
]
