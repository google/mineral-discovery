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

"""Region configuration schema, loader, and access/conservation context."""

from mineral_discovery.config.loader import evaluate_economic_context
from mineral_discovery.config.loader import load_region_config
from mineral_discovery.config.loader import region_metadata_dict
from mineral_discovery.config.loader import resolve_corridors
from mineral_discovery.config.schema import CorridorSpec
from mineral_discovery.config.schema import EconomicContext
from mineral_discovery.config.schema import ProtectedAreaQuery
from mineral_discovery.config.schema import ProtectedZoneFallback
from mineral_discovery.config.schema import RegionConfig
from mineral_discovery.config.schema import RoadNode
from mineral_discovery.config.schema import SeasonSchedule

__all__ = [
    'CorridorSpec',
    'EconomicContext',
    'ProtectedAreaQuery',
    'ProtectedZoneFallback',
    'RegionConfig',
    'RoadNode',
    'SeasonSchedule',
    'evaluate_economic_context',
    'load_region_config',
    'region_metadata_dict',
    'resolve_corridors',
]
