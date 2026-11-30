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

"""Unit tests for region JSON config schema, loader, and access context."""

from pathlib import Path
import unittest

from mineral_discovery.config import evaluate_economic_context
from mineral_discovery.config import load_region_config
from mineral_discovery.config import region_metadata_dict
from mineral_discovery.config import resolve_corridors

_CONFIGS_DIR = Path(__file__).parent.parent / 'configs'


class ConfigTest(unittest.TestCase):

  def test_load_nepal_config_completeness(self) -> None:
    cfg = load_region_config(_CONFIGS_DIR / 'nepal.json')
    self.assertEqual(cfg.region_id, 'nepal')
    self.assertEqual(cfg.country_iso3, 'NPL')
    self.assertEqual(len(cfg.corridors), 12)
    self.assertEqual(len(cfg.road_nodes), 28)
    self.assertEqual(len(cfg.protected_area_queries), 12)
    self.assertEqual(cfg.seasons.emit_month_priority(10), 0)
    self.assertEqual(cfg.seasons.emit_month_priority(7), 3)

  def test_resolve_corridors_groups_and_dedup(self) -> None:
    cfg = load_region_config(_CONFIGS_DIR / 'nepal.json')
    th = resolve_corridors(cfg, ['trans_himalaya'])
    self.assertEqual(len(th), 5)
    all_c = resolve_corridors(cfg, ['all'])
    self.assertEqual(len(all_c), 12)
    dedup = resolve_corridors(cfg, ['upper_manang', 'trans_himalaya'])
    self.assertEqual(len(dedup), 5)
    self.assertEqual(dedup[0].corridor_id, 'upper_manang')
    with self.assertRaises(ValueError):
      resolve_corridors(cfg, ['nonexistent_corridor'])

  def test_load_custom_southern_hemisphere_region_config(self) -> None:
    cfg = load_region_config(_CONFIGS_DIR / 'atacama.json')
    self.assertEqual(cfg.region_id, 'atacama')
    self.assertEqual(cfg.country_iso3, 'CHL')
    self.assertEqual(len(cfg.corridors), 1)
    corridor = resolve_corridors(cfg, ['all'])[0]
    self.assertLess(corridor.bbox.center_lat, 0.0)
    self.assertLess(corridor.bbox.center_lon, 0.0)
    meta = region_metadata_dict(cfg)
    self.assertEqual(meta['ui_title'], 'Atacama Mineral Discovery Explorer')
    self.assertEqual(
        meta['corridor_short_names']['atacama_calama_north'], 'Calama North'
    )

  def test_load_balochistan_region_config(self) -> None:
    cfg = load_region_config(_CONFIGS_DIR / 'balochistan.json')
    self.assertEqual(cfg.region_id, 'balochistan')
    self.assertEqual(cfg.country_iso3, 'PAK')
    self.assertEqual(len(cfg.corridors), 2)
    self.assertEqual(len(cfg.road_nodes), 3)
    self.assertEqual(len(resolve_corridors(cfg, ['all'])), 2)
    self.assertEqual(
        resolve_corridors(cfg, ['chagai_arc'])[0].corridor_id,
        'chagai_west_arc',
    )
    meta = region_metadata_dict(cfg)
    self.assertEqual(meta['ui_title'], 'Balochistan Mineral Discovery Explorer')

  def test_evaluate_economic_context_with_roads_and_fallback(self) -> None:
    cfg = load_region_config(_CONFIGS_DIR / 'nepal.json')
    ctx = evaluate_economic_context(83.958, 29.184, region_config=cfg)
    self.assertLess(ctx.nearest_road_km, 0.5)
    self.assertTrue(ctx.is_conservation_area)
    self.assertIn('Annapurna Conservation Area', ctx.protected_areas)

    empty_ctx = evaluate_economic_context(0.0, 0.0, region_config=None)
    self.assertEqual(empty_ctx.nearest_road_name, 'Not configured')
    self.assertFalse(empty_ctx.is_conservation_area)


if __name__ == '__main__':
  unittest.main()
