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

"""CLI entrypoint for strictly blind ground-truth validation (mineral-validate)."""

import argparse
from collections.abc import Sequence
import dataclasses
import json
import logging
import os

from mineral_discovery.config import load_region_config
from mineral_discovery.geo import load_or_fetch_boundaries
from mineral_discovery.geo import refresh_report_boundaries
from mineral_discovery.validation import evaluate_frozen_scan
from mineral_discovery.validation import format_blind_validation_markdown
from mineral_discovery.validation import load_ground_truth_json

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog='mineral-validate',
      description=(
          'Run strictly read-only blind ground-truth validation on a frozen'
          ' scan.'
      ),
  )
  parser.add_argument(
      '--output-dir',
      required=True,
      help=(
          'Frozen scan directory containing discovery_report.json and rasters/.'
      ),
  )
  parser.add_argument(
      '--ground-truth',
      required=True,
      help=(
          'Path to ground-truth localities JSON file (e.g.,'
          ' configs/nepal_ground_truth.json).'
      ),
  )
  parser.add_argument(
      '--suite',
      default='all',
      help=(
          'Ground-truth suite filter (e.g., east_midhill,'
          ' central_industrial_iron, or all).'
      ),
  )
  parser.add_argument(
      '--score-mode',
      default='auto',
      choices=('auto', 'optical', 'sar_only', 'fused'),
      help='Frozen raster layer to evaluate.',
  )
  parser.add_argument(
      '--region-config',
      default='',
      help=(
          'Optional region JSON config for boundary classification or boundary'
          ' refresh.'
      ),
  )
  parser.add_argument(
      '--cache-dir',
      default='',
      help='Optional boundary cache directory (used with --region-config).',
  )
  parser.add_argument(
      '--refresh-boundaries',
      action='store_true',
      help=(
          'Refresh ONLY boundary/conservation metadata on the frozen report'
          ' before validating.'
      ),
  )
  parser.add_argument(
      '--write-report',
      action='store_true',
      help='Write blind_validation_<suite>.md and .json into --output-dir.',
  )
  parser.add_argument('--log-level', default='INFO', help='Logging level.')
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  logging.basicConfig(
      level=getattr(logging, str(args.log_level).upper(), logging.INFO),
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
  )

  boundary_index = None
  if args.region_config and args.cache_dir:
    region_cfg = load_region_config(args.region_config)
    boundary_index = load_or_fetch_boundaries(region_cfg, args.cache_dir)
    if args.refresh_boundaries:
      stats = refresh_report_boundaries(args.output_dir, boundary_index)
      logger.info('Refreshed frozen boundary metadata: %s', stats)

  localities = load_ground_truth_json(args.ground_truth)
  summary = evaluate_frozen_scan(
      output_dir=args.output_dir,
      localities=localities,
      suite=args.suite,
      boundary_index=boundary_index,
      score_mode=args.score_mode,
  )
  md = format_blind_validation_markdown(summary)
  print(md)

  if args.write_report:
    suffix = '' if args.score_mode == 'auto' else f'_{args.score_mode}'
    out_md = os.path.join(
        args.output_dir, f'blind_validation_{args.suite}{suffix}.md'
    )
    out_json = os.path.join(
        args.output_dir, f'blind_validation_{args.suite}{suffix}.json'
    )
    with open(out_md, 'w', encoding='utf-8') as f:
      f.write(md)
    with open(out_json, 'w', encoding='utf-8') as f:
      json.dump(dataclasses.asdict(summary), f, indent=2, allow_nan=False)
    logger.info('Saved blind validation outputs to %s and %s', out_md, out_json)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
