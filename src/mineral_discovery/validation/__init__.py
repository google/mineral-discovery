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

"""Strictly read-only blind ground-truth validation metrics and evaluator."""

from mineral_discovery.validation.evaluator import BlindBenchmarkSummary
from mineral_discovery.validation.evaluator import evaluate_frozen_scan
from mineral_discovery.validation.evaluator import format_blind_validation_markdown
from mineral_discovery.validation.evaluator import GroundTruthLocality
from mineral_discovery.validation.evaluator import load_ground_truth_json
from mineral_discovery.validation.evaluator import LocalityEvaluation
from mineral_discovery.validation.metrics import geodesic_km_grid
from mineral_discovery.validation.metrics import mann_whitney_roc_auc
from mineral_discovery.validation.metrics import raster_lon_lat_grids
from mineral_discovery.validation.metrics import sample_matched_disc_distribution

__all__ = [
    'BlindBenchmarkSummary',
    'GroundTruthLocality',
    'LocalityEvaluation',
    'evaluate_frozen_scan',
    'format_blind_validation_markdown',
    'geodesic_km_grid',
    'load_ground_truth_json',
    'mann_whitney_roc_auc',
    'raster_lon_lat_grids',
    'sample_matched_disc_distribution',
]
