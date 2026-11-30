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

"""Public-domain USGS Spectral Library v7 mineral reference endmembers."""

from collections.abc import Mapping
import dataclasses
from types import MappingProxyType


@dataclasses.dataclass(frozen=True)
class MineralEndmember:
  """Diagnostic spectral reference derived from USGS Spectral Library v7."""

  mineral_id: str
  name: str
  mineral_system: str
  diagnostic_absorption_nm: tuple[float, ...]
  shoulder_windows_nm: tuple[float, float]
  s2_wavelengths_nm: tuple[float, ...]
  s2_reflectance: tuple[float, ...]
  aster_swir_wavelengths_nm: tuple[float, ...]
  aster_swir_reflectance: tuple[float, ...]


_S2_WL_NM = (490.0, 560.0, 665.0, 865.0, 1610.0, 2190.0)
_ASTER_SWIR_WL_NM = (1656.0, 2167.0, 2209.0, 2262.0, 2336.0, 2395.0)

USGS_ENDMEMBERS: Mapping[str, MineralEndmember] = MappingProxyType({
    'muscovite_lepidolite': MineralEndmember(
        mineral_id='muscovite_lepidolite',
        name='Muscovite / Lepidolite (Pegmatite Mica)',
        mineral_system='pegmatite_leucogranite',
        diagnostic_absorption_nm=(2200.0, 2345.0),
        shoulder_windows_nm=(2120.0, 2270.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.48, 0.56, 0.62, 0.68, 0.72, 0.50),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.72, 0.65, 0.44, 0.63, 0.55, 0.58),
    ),
    'tourmaline_pegmatite': MineralEndmember(
        mineral_id='tourmaline_pegmatite',
        name='Tourmaline / B-OH Pegmatite Assemblage',
        mineral_system='pegmatite_leucogranite',
        diagnostic_absorption_nm=(2245.0, 2360.0),
        shoulder_windows_nm=(2160.0, 2310.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.40, 0.46, 0.50, 0.55, 0.62, 0.45),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.62, 0.56, 0.52, 0.36, 0.48, 0.42),
    ),
    'leucogranite_quartz_feldspar': MineralEndmember(
        mineral_id='leucogranite_quartz_feldspar',
        name='Felsic Leucogranite (Quartz + Albite + Muscovite)',
        mineral_system='pegmatite_leucogranite',
        diagnostic_absorption_nm=(2205.0,),
        shoulder_windows_nm=(2120.0, 2280.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.44, 0.52, 0.58, 0.63, 0.66, 0.54),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.66, 0.61, 0.50, 0.58, 0.57, 0.56),
    ),
    'hematite_goethite_gossan': MineralEndmember(
        mineral_id='hematite_goethite_gossan',
        name='Iron-Oxide Gossan (Hematite / Goethite / Jarosite)',
        mineral_system='hydrothermal_alteration',
        diagnostic_absorption_nm=(880.0, 2265.0),
        shoulder_windows_nm=(760.0, 1050.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.12, 0.22, 0.42, 0.34, 0.54, 0.40),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.54, 0.48, 0.44, 0.34, 0.45, 0.44),
    ),
    'kaolinite_alunite_argillic': MineralEndmember(
        mineral_id='kaolinite_alunite_argillic',
        name='Argillic / Advanced Argillic Clay (Kaolinite + Alunite)',
        mineral_system='hydrothermal_alteration',
        diagnostic_absorption_nm=(2165.0, 2205.0),
        shoulder_windows_nm=(2100.0, 2270.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.35, 0.44, 0.52, 0.56, 0.64, 0.38),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.64, 0.40, 0.36, 0.56, 0.54, 0.52),
    ),
    'tethyan_calcite_dolomite': MineralEndmember(
        mineral_id='tethyan_calcite_dolomite',
        name='Carbonate Host Control (Calcite / Dolomite)',
        mineral_system='carbonate_host_control',
        diagnostic_absorption_nm=(2335.0,),
        shoulder_windows_nm=(2250.0, 2400.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.38, 0.45, 0.50, 0.53, 0.55, 0.52),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.55, 0.54, 0.53, 0.52, 0.31, 0.45),
    ),
    'magnesite_talc_dolomite': MineralEndmember(
        mineral_id='magnesite_talc_dolomite',
        name='Industrial Mg-Carbonate / Talc (Magnesite + Talc + Dolomite)',
        mineral_system='mg_carbonate_talc',
        diagnostic_absorption_nm=(2300.0, 2315.0, 2320.0),
        shoulder_windows_nm=(2240.0, 2380.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.50, 0.58, 0.63, 0.66, 0.68, 0.56),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.68, 0.66, 0.64, 0.42, 0.32, 0.50),
    ),
    'gypsum_evaporite': MineralEndmember(
        mineral_id='gypsum_evaporite',
        name='Evaporite Gypsum (CaSO4.2H2O)',
        mineral_system='mg_carbonate_talc',
        diagnostic_absorption_nm=(1750.0, 2215.0),
        shoulder_windows_nm=(1680.0, 1810.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.54, 0.62, 0.66, 0.68, 0.52, 0.38),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.52, 0.44, 0.36, 0.42, 0.40, 0.42),
    ),
    'stratiform_hematite_ironstone': MineralEndmember(
        mineral_id='stratiform_hematite_ironstone',
        name='Stratiform Banded Hematite / Goethite Ironstone',
        mineral_system='stratiform_iron',
        diagnostic_absorption_nm=(865.0, 900.0),
        shoulder_windows_nm=(750.0, 1060.0),
        s2_wavelengths_nm=_S2_WL_NM,
        s2_reflectance=(0.06, 0.09, 0.24, 0.14, 0.28, 0.26),
        aster_swir_wavelengths_nm=_ASTER_SWIR_WL_NM,
        aster_swir_reflectance=(0.28, 0.27, 0.26, 0.26, 0.25, 0.25),
    ),
})
