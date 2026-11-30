# Open-Data Multi-Sensor Mineral Discovery Loop

A region-agnostic, first-principles remote sensing and physical falsification
pipeline for bare-rock and sub-canopy mineral prospecting using **100% open
public satellite data** (zero proprietary cloud accounts or commercial APIs
required).

## Overview

Orbital mineral prospecting over rugged mountain belts suffers from severe
physical false positives: topographic cliff shadows inflate band ratios,
carbonate cliffs masquerade as bright leucogranites, seasonal snow and mudflows
produce transient anomalies, and closed forest canopies obscure surface
mineralogy.

This package implements a **three-pass closed-loop discovery and 6-gate
deterministic falsification workflow** (see
[docs/methodology.md](docs/methodology.md) for full equations, gate thresholds,
and physical limits):

1.  **Pass 1 — Corridor Reconnaissance:** Ingests open Sentinel-2 L2A,
    Copernicus DEM GLO-30, pre-2008 ASTER L1T SWIR/TIR, and optional
    dual-frequency L+C SAR (ALOS-2 PALSAR-2 + Sentinel-1 RTC) via windowed HTTP
    Range requests (no full-scene downloads). Scores pixels with parameter-free
    geometric means over robust MAD-normalized physical ratios (zero fitted
    weights).
2.  **Pass 2 — Native-Resolution Drill-Down & 5-Gate Falsification:** Resamples
    top corridor seeds at native 20 m Sentinel-2 / 30 m DEM & ASTER resolution
    and tests five deterministic physical gates (illumination/slope, multi-year
    persistence, cross-sensor ASTER agreement, bedrock vs. alluvial TPI, and
    spatial coherence/SNR).
3.  **Pass 3 — NASA EMIT 285-Band Hyperspectral & JPL Tetracorder (Gate 6):**
    Streams ~25 KB OPeNDAP DAP4 subsets (`EMITL2ARFL` + `EMITL2BMIN`) with a
    first-principles sunlit continuum floor (blocking cliff-shadow noise) and
    linear red-edge vegetation unmixing for forested rock windows.

### Supported Mineral Tracks (`--tracks`)

Pass one or more comma-separated track IDs—or the shorthand `all4` to scan all
four simultaneously:

| Track ID | Target Mineral System | Diagnostic Physical Signature |
| :--- | :--- | :--- |
| `pegmatite_leucogranite` | Felsic pegmatites & leucogranite margins | High felsic brightness, Al-OH (2200 nm) & B-OH (2250 nm) absorption, ASTER TIR Quartz Index, lithologic contact gradient |
| `hydrothermal_alteration` | Gossans & hydrothermal clay halos | Ferric iron slope + 880 nm crystal-field dip, argillic/phyllic clay (2165/2200 nm), structural lineaments |
| `mg_carbonate_talc` | Industrial magnesite, talc, high-Mg dolomite & gypsum | ASTER/EMIT Mg-shifted CO₃/Mg-OH (2300–2328 nm vs. calcite ≥2335 nm), gypsum 1750 nm dip, ASTER TIR Carbonate Index |
| `stratiform_iron` | Sedimentary / banded hematite-goethite ironstone | Strong 860–930 nm Fe³⁺ crystal-field absorption, low visible albedo (dense ironstone), non-carbonate SWIR control |
| `all4` *(shorthand)* | All four mineral tracks above | Equivalent to passing all four track IDs together |

## Package Structure

```text
configs/                    Region & blind ground-truth JSON configs + schema guide
  README.md                 Detailed guide to writing your own region & ground-truth JSONs
  atacama.json              1-corridor Southern Hemisphere arid starter config (Atacama, Chile)
  balochistan.json          2-corridor arid magmatic arc & ophiolite config (Balochistan, Pakistan)
  nepal.json                12-corridor high-alpine & forested mid-hill config (Nepal)
  nepal_ground_truth.json   26 published blind validation localities (Nepal)
docs/
  methodology.md            Physical scoring equations, 6-gate criteria & known limits
src/mineral_discovery/
  config/                   RegionConfig schema, JSON loader & non-scoring access context
  geo/                      Global WGS84/UTM math, GeoBoundaries/OSM masking, HTTP COG reader
  physics/                  USGS v7 endmembers, DEM terrain, S2/ASTER spectroscopy, L+C SAR
  sensors/                  Zero-credential Element84, Planetary Computer & NASA CMR fetchers
  emit/                     NASA EMIT 285-band spectrum analyzer & OPeNDAP DAP4 client
  pipeline/                 3-pass discovery loop, 5/6-gate falsifier & report/GeoJSON export
  validation/               Unbiased Mann-Whitney ROC-AUC & matched-disc blind evaluator
  viewer/                   XYZ RGBA tile renderer, threaded HTTP API & Leaflet web UI
  cli/                      Command-line entrypoints installed via pyproject.toml
tests/                      Standalone unit test suite (stdlib unittest / pytest)
```

## CLI Binaries at a Glance

Installing the package exposes four command-line tools:

| Binary | Purpose | Main Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `mineral-discover` | Runs Pass-1 reconnaissance and Pass-2 native-resolution 5-gate drill-down | `--region-config`, `--corridors`, `--tracks`, `--output-dir` | `discovery_report.json`, `targets.geojson`, `summary.md`, `boundaries.geojson`, `rasters/*.npz`, `thumbnails/*.png` |
| `mineral-verify-emit` | Runs Pass-3 live NASA EMIT 285-band + JPL Tetracorder Gate-6 verification on an existing scan | `--output-dir`, `--region-config` (optional), NASA Earthdata token | Updates `discovery_report.json`, `targets.geojson`, and `summary.md` in place with 6-gate verdicts and 285-band curves |
| `mineral-validate` | Runs strictly read-only blind ground-truth validation (ROC-AUC, matched-disc percentiles, Lift@Top-K) | `--output-dir`, `--ground-truth`, `--suite` | Prints Markdown report (optionally saves `blind_validation_<suite>.md`/`.json`) |
| `mineral-serve` | Launches the local open-source Leaflet interactive map & spectral dossier explorer | `--output-dir`, `--region-config` (optional), `--port` | Serves web UI, dynamic XYZ RGBA prospectivity tiles, boundaries, and thumbnails on `http://localhost:<port>` |

## Installation

Requires Python 3.10+.

```bash
pip install -e ".[dev]"
```

## Quick Start (Any Geographic Region)

The minimal starter config [`configs/atacama.json`](configs/atacama.json)
defines a single arid corridor in Northern Chile (`atacama_calama_north`) and
demonstrates the full workflow anywhere on Earth—UTM zones (`EPSG:32601..32660`
North / `EPSG:32701..32760` South) are resolved automatically. (A 2-corridor
arid Eastern Hemisphere config is also included in
[`configs/balochistan.json`](configs/balochistan.json).)

See [configs/README.md](configs/README.md) to configure your own bounding boxes,
dry-season windows, roads, and protected areas without editing any Python code.

### 1. Run Discovery (Passes 1 & 2)

```bash
mineral-discover \
  --region-config configs/atacama.json \
  --corridors all \
  --tracks all4 \
  --output-dir ./out/atacama_scan
```

### 2. Run NASA EMIT 285-Band Verification (Pass 3 / Gate 6)

Sign up for a **free** NASA Earthdata Login account at
<https://urs.earthdata.nasa.gov/users/new>. Once logged in, generate a bearer
token at `https://urs.earthdata.nasa.gov/users/<user_id>/user_tokens` (replacing
`<user_id>` with your Earthdata username), then export `EARTHDATA_TOKEN` or save
it to `~/.earthdata_token`:

```bash
mineral-verify-emit \
  --output-dir ./out/atacama_scan \
  --region-config configs/atacama.json \
  --max-workers 4
```

### 3. Launch the Interactive Leaflet Explorer

```bash
mineral-serve \
  --output-dir ./out/atacama_scan \
  --region-config configs/atacama.json \
  --port 8765
```

Open `http://localhost:8765` in your browser. Hold **Space** to temporarily hide
heatmap overlays and inspect the underlying satellite imagery.

### 4. Optional: Strictly Blind Ground-Truth Validation

If you have an independent catalog of published mineral occurrences (never used
during scoring), evaluate a frozen scan blindly:

```bash
mineral-validate \
  --output-dir ./out/atacama_scan \
  --ground-truth path/to/ground_truth.json \
  --suite all \
  --write-report
```

### Worked Example: Nepal (Arid High-Alpine & Forested Mid-Hills)

A full multi-corridor reference setup is included in
[`configs/nepal.json`](configs/nepal.json) (12 corridors grouped into
`trans_himalaya`, `east_midhill`, `central_industrial_iron`, and `all`) with 26
blind validation records in
[`configs/nepal_ground_truth.json`](configs/nepal_ground_truth.json):

```bash
# Arid rain-shadow alpine basins (2 corridors, all 4 mineral tracks)
mineral-discover \
  --region-config configs/nepal.json \
  --corridors upper_manang,upper_mustang \
  --tracks all4 \
  --output-dir ./out/nepal_arid

# Forested mid-hill belts (relaxed rock-window NDVI + L/C SAR + 3,800 m treeline split)
mineral-discover \
  --region-config configs/nepal.json \
  --corridors east_midhill \
  --tracks all4 \
  --window-mining \
  --enable-sar-fusion \
  --stratify-elevation-m 3800 \
  --suppress-pass1-carbonates \
  --output-dir ./out/nepal_forested

# Strictly blind validation against published geological survey records
mineral-validate \
  --output-dir ./out/nepal_forested \
  --ground-truth configs/nepal_ground_truth.json \
  --suite east_midhill
```

## Key CLI Flags Explained

### `mineral-discover`

| Flag | Default | What It Does & When to Use It |
| :--- | :--- | :--- |
| `--tracks` | `pegmatite_leucogranite,hydrothermal_alteration` | Comma-separated mineral tracks to scan, or `all4` for all four systems. |
| `--coarse-pixel-size-m` | `180.0` | Pass-1 reconnaissance grid spacing in meters (larger = faster corridor sweeps; smaller = catches narrower outcrops). |
| `--fine-pixel-size-m` | `20.0` | Pass-2 native drill-down pixel spacing in meters around each Pass-1 seed. |
| `--candidates-per-track` | `4` | Maximum spatially separated Pass-1 seeds drilled down per track per corridor. |
| `--window-mining` | `false` | Relaxes NDVI bare-rock thresholds (`0.18 → 0.34` Pass 1, `0.18 → 0.24` Pass 2) to retain small bare-rock windows (landslide scars, road cuts, river gorges) in forested belts. |
| `--enable-sar-fusion` | `false` | Fuses ALOS-2 PALSAR-2 L-band (23.6 cm) and Sentinel-1 RTC C-band (5.6 cm) radar structure to map faults and structural traps beneath closed forest canopy. |
| `--stratify-elevation-m` | `0.0` (off) | Splits Pass-1 seed slots 50/50 below vs. above an elevation threshold (meters)—typically the regional treeline (e.g., `3800` in the Himalaya, `2500` in temperate ranges)—so extensive alpine scree does not crowd out lower-elevation valleys. Leave `0` in uniform arid deserts. |
| `--suppress-pass1-carbonates` | `false` | Applies ASTER 2336 nm CO₃ attenuation during Pass-1 pegmatite scoring so bright limestone/dolomite cliffs do not consume pegmatite drill-down slots. |
| `--no-aster-coarse` | `false` | Skips pre-2008 ASTER SWIR/TIR during Pass 1 (faster coarse scan; ASTER is still fetched during Pass-2 drill-down). |
| `--no-strict-border` | `false` | Disables GeoBoundaries country-border clipping and OSM protected-area vector fetching. |

### `mineral-verify-emit` & `mineral-validate`

| Binary / Flag | Default | What It Does |
| :--- | :--- | :--- |
| `verify-emit --only-warn-or-missing` | `false` | Re-runs Gate 6 only on targets missing EMIT data or previously marked `WARN`. |
| `verify-emit --only-shadow` | `false` | Re-runs Gate 6 only on targets whose existing EMIT spectrum fell below the sunlit continuum floor, searching for brighter overpasses. |
| `verify-emit --include-falsified` | `false` | Also runs EMIT Gate 6 on targets already rejected by Gates 1–5. |
| `validate --score-mode` | `auto` | Which frozen raster layer to evaluate: `auto` (fused if SAR exists, else optical), `optical`, `sar_only`, or `fused`. |
| `validate --refresh-boundaries` | `false` | Refreshes *only* border/protected-area metadata on a frozen scan without modifying any scores, gates, or rasters. |

## Output Directory Layout

Every run writes a self-contained directory that can be inspected directly or
served by `mineral-serve`:

```text
<output-dir>/
  discovery_report.json   Full structured report (regions, targets, 5/6 gates, spectra, metadata)
  targets.geojson         GIS-ready GeoJSON FeatureCollection of all candidate & falsified targets
  summary.md              Human-readable Markdown summary table
  boundaries.geojson      Simplified vector country border & protected-area polygons (if enabled)
  rasters/<corridor>.npz  Coarse prospectivity score grids & masks for tile rendering / blind eval
  thumbnails/<id>_*.png   20 m Sentinel-2 true-color RGB and SWIR (B12/B11/B8A) outcrop crops
  cache/                  Cached STAC/boundary downloads (reused across runs)
```

## Running Tests

```bash
pytest
# or using Python standard library only:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Open Public Data Licenses

All ingested satellite and geospatial inputs are open-license public datasets:

-   **Sentinel-2 L2A & Copernicus DEM GLO-30:** Copernicus Open Data (ESA / EU)
-   **ASTER L1T SWIR/TIR:** NASA / METI Open Data via Microsoft Planetary
    Computer
-   **ALOS-2 PALSAR-2 Mosaic:** JAXA Open Data via Microsoft Planetary Computer
-   **Sentinel-1 RTC:** Copernicus Open Data via Microsoft Planetary Computer
-   **NASA EMIT L2A / L2B:** NASA Earthdata Open Science
-   **USGS Spectral Library v7:** Public Domain
-   **Country Borders & Protected Areas:** GeoBoundaries (CC BY 4.0) &
    OpenStreetMap (ODbL)
-   **Explorer Basemaps:** Leaflet (BSD-2-Clause), Esri World Imagery,
    OpenTopoMap (CC-BY-SA), OpenStreetMap (ODbL)

## Vulnerability Reporting

Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## Disclaimer

This is not an officially supported Google product.

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
