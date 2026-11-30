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

"""CLI entrypoint for the multi-pass mineral discovery scan (mineral-discover)."""

import argparse
from collections.abc import Sequence
import logging
import os

from mineral_discovery.config import load_region_config
from mineral_discovery.config import resolve_corridors
from mineral_discovery.geo import load_or_fetch_boundaries
from mineral_discovery.pipeline import DiscoveryConfig
from mineral_discovery.pipeline import resolve_tracks
from mineral_discovery.pipeline import run_discovery_pipeline
from mineral_discovery.sensors import OpenStacBackend

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog='mineral-discover',
      description='Run the open-data multi-sensor mineral discovery loop.',
  )
  parser.add_argument(
      '--region-config',
      required=True,
      help='Path to region JSON config file (e.g., configs/nepal.json).',
  )
  parser.add_argument(
      '--corridors',
      default='',
      help=(
          'Comma-separated corridor IDs or group alias (defaults to config'
          ' default_group).'
      ),
  )
  parser.add_argument(
      '--output-dir',
      required=True,
      help=(
          'Output directory for rasters, thumbnails, GeoJSON, and JSON report.'
      ),
  )
  parser.add_argument(
      '--cache-dir',
      default='',
      help='Optional local disk cache directory for downloaded raster arrays.',
  )
  parser.add_argument(
      '--coarse-pixel-size-m',
      type=float,
      default=180.0,
      help='Pass-1 corridor reconnaissance ground sampling distance in meters.',
  )
  parser.add_argument(
      '--fine-pixel-size-m',
      type=float,
      default=20.0,
      help=(
          'Pass-2 high-resolution drill-down ground sampling distance in'
          ' meters.'
      ),
  )
  parser.add_argument(
      '--candidates-per-track',
      type=int,
      default=4,
      help='Maximum Pass-1 candidate seeds per mineral track per corridor.',
  )
  parser.add_argument(
      '--no-aster-coarse',
      action='store_true',
      help='Disable ASTER SWIR/TIR fusion during Pass-1 coarse reconnaissance.',
  )
  parser.add_argument(
      '--no-strict-border',
      action='store_true',
      help=(
          'Skip GeoBoundaries country border clipping and OSM protected-area'
          ' masking.'
      ),
  )
  parser.add_argument(
      '--window-mining',
      action='store_true',
      help=(
          'Relax NDVI thresholds (0.34 coarse / 0.24 fine) for forested rock'
          ' windows.'
      ),
  )
  parser.add_argument(
      '--enable-sar-fusion',
      action='store_true',
      help=(
          'Fuse dual-frequency ALOS-2 PALSAR-2 L-band + Sentinel-1 RTC C-band'
          ' SAR.'
      ),
  )
  parser.add_argument(
      '--suppress-pass1-carbonates',
      action='store_true',
      help=(
          'Apply ASTER 2336 nm CO3 carbonate pre-suppression in Pass-1'
          ' pegmatite scoring.'
      ),
  )
  parser.add_argument(
      '--stratify-elevation-m',
      type=float,
      default=0.0,
      help=(
          'Optional treeline elevation (m) for stratified Pass-1 seeding (0'
          ' disables).'
      ),
  )
  parser.add_argument(
      '--tracks',
      default='pegmatite_leucogranite,hydrothermal_alteration',
      help=(
          'Comma-separated tracks: pegmatite_leucogranite,'
          ' hydrothermal_alteration, mg_carbonate_talc, stratiform_iron, or'
          ' all4.'
      ),
  )
  parser.add_argument(
      '--log-level',
      default='INFO',
      help='Python logging level (DEBUG, INFO, WARNING, ERROR).',
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  logging.basicConfig(
      level=getattr(logging, str(args.log_level).upper(), logging.INFO),
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
  )

  region_cfg = load_region_config(args.region_config)
  requested = [c.strip() for c in args.corridors.split(',') if c.strip()]
  corridors = resolve_corridors(region_cfg, requested)
  tracks = resolve_tracks(
      [t.strip() for t in args.tracks.split(',') if t.strip()]
  )
  cache_dir = args.cache_dir or os.path.join(args.output_dir, 'cache')

  backend = OpenStacBackend(cache_dir=cache_dir, seasons=region_cfg.seasons)
  boundary_index = (
      None
      if args.no_strict_border
      else load_or_fetch_boundaries(region_cfg, cache_dir)
  )
  config = DiscoveryConfig(
      coarse_pixel_size_m=args.coarse_pixel_size_m,
      fine_pixel_size_m=args.fine_pixel_size_m,
      candidates_per_track=args.candidates_per_track,
      include_aster_coarse=not args.no_aster_coarse,
      coarse_max_ndvi=0.34 if args.window_mining else 0.18,
      fine_max_ndvi=0.24 if args.window_mining else 0.18,
      enable_sar_fusion=args.enable_sar_fusion,
      suppress_pass1_carbonates=args.suppress_pass1_carbonates,
      stratify_elevation_m=(
          args.stratify_elevation_m if args.stratify_elevation_m > 0.0 else None
      ),
      tracks=tracks,
  )
  summaries, targets = run_discovery_pipeline(
      backend=backend,
      corridors=corridors,
      output_dir=args.output_dir,
      config=config,
      region_config=region_cfg,
      boundary_index=boundary_index,
  )
  verified = sum(1 for t in targets if t.verdict == 'VERIFIED_CANDIDATE')
  provisional = sum(1 for t in targets if t.verdict == 'PROVISIONAL_TARGET')
  falsified = sum(1 for t in targets if t.verdict == 'FALSIFIED_REJECTED')
  logger.info(
      'Discovery loop complete across %d corridors: %d verified, '
      '%d provisional, %d falsified. Outputs in %s',
      len(summaries),
      verified,
      provisional,
      falsified,
      args.output_dir,
  )
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
