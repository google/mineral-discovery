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

"""First-principles terrain, optical spectroscopy, and SAR geophysics."""

from mineral_discovery.physics.endmembers import MineralEndmember
from mineral_discovery.physics.endmembers import USGS_ENDMEMBERS
from mineral_discovery.physics.sar import calibrate_palsar_dn_to_db
from mineral_discovery.physics.sar import compute_sar_structural_prospectivity
from mineral_discovery.physics.sar import fuse_optical_and_sar
from mineral_discovery.physics.sar import fuse_single_track_with_sar
from mineral_discovery.physics.sar import linear_gamma0_to_db
from mineral_discovery.physics.sar import MultiModalFusionResult
from mineral_discovery.physics.sar import SarStack
from mineral_discovery.physics.sar import SarStructuralResult
from mineral_discovery.physics.spectral import ASTER_SWIR_ESUN
from mineral_discovery.physics.spectral import ASTER_SWIR_UCC
from mineral_discovery.physics.spectral import ASTER_TIR_UCC
from mineral_discovery.physics.spectral import AsterStack
from mineral_discovery.physics.spectral import build_bare_rock_mask
from mineral_discovery.physics.spectral import calibrate_aster_swir
from mineral_discovery.physics.spectral import calibrate_aster_tir
from mineral_discovery.physics.spectral import compute_aster_mineral_indices
from mineral_discovery.physics.spectral import compute_prospectivity
from mineral_discovery.physics.spectral import continuum_removed_band_depth
from mineral_discovery.physics.spectral import match_best_usgs_endmember
from mineral_discovery.physics.spectral import normalize_parameter_free
from mineral_discovery.physics.spectral import parameter_free_geometric_mean
from mineral_discovery.physics.spectral import ProspectivityResult
from mineral_discovery.physics.spectral import Sentinel2Stack
from mineral_discovery.physics.spectral import spectral_angle_rad
from mineral_discovery.physics.terrain import compute_solar_incidence_cos
from mineral_discovery.physics.terrain import compute_terrain_metrics
from mineral_discovery.physics.terrain import TerrainMetrics

__all__ = [
    'ASTER_SWIR_ESUN',
    'ASTER_SWIR_UCC',
    'ASTER_TIR_UCC',
    'AsterStack',
    'MineralEndmember',
    'MultiModalFusionResult',
    'ProspectivityResult',
    'SarStack',
    'SarStructuralResult',
    'Sentinel2Stack',
    'TerrainMetrics',
    'USGS_ENDMEMBERS',
    'build_bare_rock_mask',
    'calibrate_aster_swir',
    'calibrate_aster_tir',
    'calibrate_palsar_dn_to_db',
    'compute_aster_mineral_indices',
    'compute_prospectivity',
    'compute_sar_structural_prospectivity',
    'compute_solar_incidence_cos',
    'compute_terrain_metrics',
    'continuum_removed_band_depth',
    'fuse_optical_and_sar',
    'fuse_single_track_with_sar',
    'linear_gamma0_to_db',
    'match_best_usgs_endmember',
    'normalize_parameter_free',
    'parameter_free_geometric_mean',
    'spectral_angle_rad',
]
