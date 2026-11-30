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

"""CLI entrypoint for the interactive Leaflet map explorer (mineral-serve)."""

import argparse
from collections.abc import Sequence
import logging

from mineral_discovery.config import load_region_config
from mineral_discovery.viewer import serve_explorer


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog='mineral-serve',
      description=(
          'Launch the local open-source Leaflet mineral discovery explorer.'
      ),
  )
  parser.add_argument(
      '--output-dir',
      required=True,
      help=(
          'Scan output directory containing discovery_report.json and rasters/.'
      ),
  )
  parser.add_argument(
      '--region-config',
      default='',
      help=(
          'Optional region JSON config to provide UI title and corridor short'
          ' names.'
      ),
  )
  parser.add_argument(
      '--host',
      default='0.0.0.0',
      help='Bind address (default 0.0.0.0).',
  )
  parser.add_argument(
      '--port',
      type=int,
      default=8765,
      help='TCP port to listen on (default 8765).',
  )
  parser.add_argument('--log-level', default='INFO', help='Logging level.')
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  logging.basicConfig(
      level=getattr(logging, str(args.log_level).upper(), logging.INFO),
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
  )
  region_cfg = (
      load_region_config(args.region_config) if args.region_config else None
  )
  serve_explorer(
      output_dir=args.output_dir,
      host=args.host,
      port=args.port,
      region_config=region_cfg,
  )
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
