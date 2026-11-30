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

"""CLI entrypoint for NASA EMIT Gate-6 verification (mineral-verify-emit)."""

import argparse
from collections.abc import Sequence
import logging

from mineral_discovery.config import load_region_config
from mineral_discovery.config import SeasonSchedule
from mineral_discovery.pipeline import run_emit_enrichment

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog='mineral-verify-emit',
      description=(
          'Enrich a discovery report with live NASA EMIT 285-band Gate-6'
          ' verification.'
      ),
  )
  parser.add_argument(
      '--output-dir',
      required=True,
      help='Directory containing discovery_report.json to enrich.',
  )
  parser.add_argument(
      '--region-config',
      default='',
      help=(
          'Optional region JSON config providing dry-season EMIT month priority'
          ' tiers.'
      ),
  )
  parser.add_argument(
      '--earthdata-token-file',
      default='',
      help=(
          'Path to NASA Earthdata token file (defaults to EARTHDATA_TOKEN env'
          ' or ~/.earthdata_token).'
      ),
  )
  parser.add_argument(
      '--max-workers',
      type=int,
      default=4,
      help='Concurrent NASA OPeNDAP worker threads (1..8).',
  )
  parser.add_argument(
      '--include-falsified',
      action='store_true',
      help='Also verify targets already marked FALSIFIED_REJECTED.',
  )
  parser.add_argument(
      '--only-warn-or-missing',
      action='store_true',
      help='Re-verify only targets whose Gate 6 status is WARN or missing.',
  )
  parser.add_argument(
      '--only-shadow',
      action='store_true',
      help=(
          'Re-verify only targets whose existing EMIT spectrum is below the'
          ' sunlit floor.'
      ),
  )
  parser.add_argument('--log-level', default='INFO', help='Logging level.')
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  logging.basicConfig(
      level=getattr(logging, str(args.log_level).upper(), logging.INFO),
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
  )
  seasons = (
      load_region_config(args.region_config).seasons
      if args.region_config
      else SeasonSchedule()
  )
  stats = run_emit_enrichment(
      output_dir=args.output_dir,
      token_file=args.earthdata_token_file,
      seasons=seasons,
      max_workers=max(1, min(8, args.max_workers)),
      include_falsified=args.include_falsified,
      only_warn_or_missing=args.only_warn_or_missing,
      only_shadow=args.only_shadow,
  )
  logger.info('EMIT Gate-6 verification complete: %s', stats)
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
