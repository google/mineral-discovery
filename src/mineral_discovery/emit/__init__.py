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

"""NASA EMIT 285-band hyperspectral analysis and OPeNDAP DAP4 client."""

from mineral_discovery.emit.opendap import decode_nc_string
from mineral_discovery.emit.opendap import EmitGranuleGeometry
from mineral_discovery.emit.opendap import EmitOpendapClient
from mineral_discovery.emit.opendap import load_earthdata_token
from mineral_discovery.emit.opendap import parse_dmr_geometry
from mineral_discovery.emit.spectrum import analyze_emit_spectrum
from mineral_discovery.emit.spectrum import EmitVerificationResult
from mineral_discovery.emit.spectrum import MIN_ABS_REFLECTANCE_DROP
from mineral_discovery.emit.spectrum import MIN_SUNLIT_SWIR_CONTINUUM
from mineral_discovery.emit.spectrum import MIN_SUNLIT_VNIR_CONTINUUM
from mineral_discovery.emit.spectrum import unmix_partial_vegetation

__all__ = [
    'EmitGranuleGeometry',
    'EmitOpendapClient',
    'EmitVerificationResult',
    'MIN_ABS_REFLECTANCE_DROP',
    'MIN_SUNLIT_SWIR_CONTINUUM',
    'MIN_SUNLIT_VNIR_CONTINUUM',
    'analyze_emit_spectrum',
    'decode_nc_string',
    'load_earthdata_token',
    'parse_dmr_geometry',
    'unmix_partial_vegetation',
]
