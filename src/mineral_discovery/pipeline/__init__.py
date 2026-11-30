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

"""Three-pass mineral discovery pipeline, falsification gates, and reporting."""

from mineral_discovery.pipeline.artifacts import render_rgb_crop
from mineral_discovery.pipeline.artifacts import sanitize_json
from mineral_discovery.pipeline.artifacts import write_discovery_outputs
from mineral_discovery.pipeline.artifacts import write_emit_summary_md
from mineral_discovery.pipeline.emit_enrichment import run_emit_enrichment
from mineral_discovery.pipeline.gates import classify_verdict
from mineral_discovery.pipeline.gates import evaluate_five_falsification_gates
from mineral_discovery.pipeline.gates import reclassify_six_gates
from mineral_discovery.pipeline.gates import robust_mad_z
from mineral_discovery.pipeline.models import ALL_MINERAL_TRACKS
from mineral_discovery.pipeline.models import CandidateTarget
from mineral_discovery.pipeline.models import CoarseCandidate
from mineral_discovery.pipeline.models import DiscoveryConfig
from mineral_discovery.pipeline.models import GateVerdict
from mineral_discovery.pipeline.models import RegionScanSummary
from mineral_discovery.pipeline.models import resolve_tracks
from mineral_discovery.pipeline.runner import drill_down_candidate
from mineral_discovery.pipeline.runner import run_discovery_pipeline
from mineral_discovery.pipeline.seeding import extract_coarse_candidates
from mineral_discovery.pipeline.seeding import extract_stratified_coarse_candidates

__all__ = [
    'ALL_MINERAL_TRACKS',
    'CandidateTarget',
    'CoarseCandidate',
    'DiscoveryConfig',
    'GateVerdict',
    'RegionScanSummary',
    'classify_verdict',
    'drill_down_candidate',
    'evaluate_five_falsification_gates',
    'extract_coarse_candidates',
    'extract_stratified_coarse_candidates',
    'reclassify_six_gates',
    'render_rgb_crop',
    'resolve_tracks',
    'robust_mad_z',
    'run_discovery_pipeline',
    'run_emit_enrichment',
    'sanitize_json',
    'write_discovery_outputs',
    'write_emit_summary_md',
]
