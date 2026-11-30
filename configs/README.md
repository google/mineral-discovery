# Configuration Guide (`configs/`)

All geographic, seasonal, road-access, protected-area, and blind ground-truth
details are isolated in plain JSON files under `configs/`. You can run the
mineral discovery pipeline anywhere on Earth by writing a single JSON region
config—no Python edits are required.

## Included Configurations

| File | Purpose |
| :--- | :--- |
| [`atacama.json`](atacama.json) | Minimal 1-corridor Southern Hemisphere arid starter config (Northern Atacama, Chile) |
| [`balochistan.json`](balochistan.json) | 2-corridor arid Eastern Hemisphere config (Chagai Magmatic Arc & Muslim Bagh Ophiolite, Balochistan, Pakistan) |
| [`nepal.json`](nepal.json) | Complete 12-corridor configuration covering arid alpine basins, forested mid-hills, and central industrial belts |
| [`nepal_ground_truth.json`](nepal_ground_truth.json) | 26 published geological survey / Mindat localities used for strictly read-only blind validation |

--------------------------------------------------------------------------------

## 1. Region Configuration Schema

A region JSON file (passed via `--region-config`) has seven top-level sections:

```json
{
  "region_id": "my_belt",
  "name": "My Mountain Belt Mineral Discovery",
  "ui_title": "My Belt Mineral Explorer",
  "country_iso3": "PER",
  "country_name": "Peru",
  "default_group": "all",
  "corridor_groups": { ... },
  "seasons": { ... },
  "corridors": [ ... ],
  "road_nodes": [ ... ],
  "protected_area_queries": [ ... ],
  "protected_zone_fallbacks": [ ... ]
}
```

### Top-Level Metadata

| Field | Required | Description |
| :--- | :---: | :--- |
| `region_id` | Yes | Short lowercase identifier used for cache filenames and report metadata (e.g., `"atacama"`, `"balochistan"`, `"nepal"`). |
| `name` | No | Human-readable project name used in Markdown reports. Defaults to `region_id`. |
| `ui_title` | No | Browser `<title>` and sidebar heading displayed in `mineral-serve`. Defaults to `name`. |
| `country_iso3` | No | 3-letter ISO 3166-1 alpha-3 code (e.g., `"CHL"`, `"PER"`, `"USA"`, `"AUS"`, `"NPL"`). When set (and `--no-strict-border` is not passed), the pipeline automatically fetches the official ADM0 country border from GeoBoundaries (CC BY 4.0) and clips all rasters and targets strictly inside that border. Set to `null` or omit for cross-border / bbox-only scans. |
| `country_name` | No | Display label for the border polygon and the `"All <country_name>"` chip in the UI. |
| `default_group` | No | Corridor group alias used when `--corridors` is omitted on the CLI. Defaults to `"all"`. |

### `corridors` (Required)

List of rectangular scanning windows. Keep each corridor roughly **40–100 km
across** (~1,500–6,000 km²) so Pass-1 coarse grids fit comfortably in memory and
span cohesive geological domains.

```json
{
  "corridor_id": "atacama_calama_north",
  "name": "Northern Atacama Porphyry Corridor (Antofagasta)",
  "short_name": "Calama North",
  "admin_unit": "Antofagasta",
  "sub_units": ["El Loa"],
  "bbox": [-69.15, -22.50, -68.55, -21.95],
  "geological_setting": "Arid Central Andean Domeyko Fault System porphyry belt."
}
```

| Field | Required | Description |
| :--- | :---: | :--- |
| `corridor_id` | Yes | Unique lowercase slug used for target IDs (e.g., `ATACAMA_CALAMA_NORTH_HYD_01`) and raster filenames (`rasters/<corridor_id>.npz`). |
| `name` | Yes | Full display name shown in reports and target dossiers. |
| `short_name` | No | Compact label rendered on corridor filter chips in the Leaflet UI. |
| `admin_unit` | No | Province, state, or region name recorded in summary tables. |
| `sub_units` | No | Optional list of districts, counties, or municipalities intersected. |
| `bbox` | Yes | WGS 84 (EPSG:4326) bounding box ordered strictly as **`[lon_min, lat_min, lon_max, lat_max]`** (negative values for West longitude / South latitude). |
| `geological_setting` | No | Free-text tectonic/lithologic summary for documentation. |

### `corridor_groups` (Optional)

Named aliases expanding to lists of `corridor_id` entries so users can run
`--corridors <group_name>` instead of listing every corridor. An `"all"` group
containing all defined corridors is synthesized automatically if omitted.

```json
"corridor_groups": {
  "all": ["corridor_a", "corridor_b"],
  "arid_north": ["corridor_a"],
  "forested_south": ["corridor_b"]
}
```

### `seasons` (Recommended)

Controls clear-sky, snow-minimum acquisition windows for your regional climate
(monsoon vs. Mediterranean vs. austral winter). If omitted, defaults to
Northern-Hemisphere autumn dry windows (Oct–Nov).

```json
"seasons": {
  "primary_windows": [
    "2024-04-01T00:00:00Z/2024-06-30T23:59:59Z",
    "2025-04-01T00:00:00Z/2025-06-30T23:59:59Z"
  ],
  "secondary_windows": [
    "2023-04-01T00:00:00Z/2023-06-30T23:59:59Z",
    "2022-04-01T00:00:00Z/2022-06-30T23:59:59Z"
  ],
  "sar_cband_datetime": "2024-04-01T00:00:00Z/2025-06-30T23:59:59Z",
  "aster_preferred_months": [4, 5, 6, 9, 10],
  "aster_shoulder_months": [3, 7, 8, 11],
  "emit_month_priority_tiers": [
    [4, 5, 6, 9, 10],
    [3, 7, 8, 11],
    [1, 2, 12]
  ]
}
```

| Field | Description |
| :--- | :--- |
| `primary_windows` | Ordered ISO-8601 STAC datetime ranges for Sentinel-2 Epoch 1 (pick your clearest, minimum-snow dry season from recent years). |
| `secondary_windows` | Independent Sentinel-2 Epoch 2 windows used by **Gate 2 (Multi-Epoch Bedrock Persistence)**. **Important:** pick prior years (separated by ≥1 wet/winter cycle) rather than the same month of the same year so transient mudflows, snow patches, and soil moisture are caught. |
| `sar_cband_datetime` | Date window for Sentinel-1 RTC ascending + descending C-band backscatter averaging (used when `--enable-sar-fusion` is enabled). |
| `aster_preferred_months` | Calendar months (`1..12`) with minimum cloud/snow for ranking historical 2000–2008 ASTER SWIR/TIR scenes (0 penalty). |
| `aster_shoulder_months` | Secondary acceptable months for ASTER scene ranking (moderate penalty; remaining months get highest penalty). |
| `emit_month_priority_tiers` | List of month lists from highest priority (`tier 0`) to lowest priority when querying NASA CMR for EMIT 285-band overpasses. Put dry, high-sun months first and cloudy/winter-shadow months last. |

### `road_nodes` (Optional — Non-Scoring)

Named highway or trailhead waypoints used purely to report straight-line hauling
distance (`nearest_road_km`, `nearest_road_name`) for field logistics. Road
proximity **never influences** prospectivity scores or gate verdicts.

```json
{
  "name": "Ruta 25 / Calama Highway",
  "lon": -68.9237,
  "lat": -22.4567,
  "corridor_type": "paved_highway"
}
```

Recommended `corridor_type` values: `"paved_highway"`, `"gravel_corridor"`, or
`"seasonal_track"`. Can be `[]` if not needed.

### `protected_area_queries` & `protected_zone_fallbacks` (Optional — Non-Scoring)

Used to flag targets falling inside National Parks, Conservation Areas, or
Reserves and to render vector boundaries in the Leaflet explorer. Like roads,
conservation status **never alters physical scoring**.

-   `protected_area_queries`: Queried once against OpenStreetMap Nominatim
    (ODbL) and cached locally in `<cache_dir>`.

    ```json
    {
      "name": "Annapurna Conservation Area",
      "category": "CONSERVATION_AREA",
      "osm_query": "Annapurna Conservation Area, Nepal"
    }
    ```

    -   `category`: `"NATIONAL_PARK"`, `"CONSERVATION_AREA"`,
        `"HUNTING_RESERVE"`, or custom uppercase tag. Priority when overlapping
        is `NATIONAL_PARK > CONSERVATION_AREA > other`.
    -   **Tip:** If an English Nominatim query does not return a polygon for a
        park, test the local official language name on OpenStreetMap (for
        example, `configs/nepal.json` uses `'कञ्चनजङ्घा संरक्षण क्षेत्र'` for
        Kanchenjunga Conservation Area).
-   `protected_zone_fallbacks`: Optional coarse bounding-box fallback used only
    when `--no-strict-border` is set or no vector boundary index is loaded.

--------------------------------------------------------------------------------

## 2. Blind Ground-Truth Schema (`*_ground_truth.json`)

Used exclusively by `mineral-validate` to audit frozen prospectivity rasters
without leaking labels into algorithm parameters:

```json
{
  "description": "Published survey mineral localities for strictly read-only blind validation.",
  "localities": [
    {
      "locality_id": "kharidhunga_magnesite",
      "name": "Kharidhunga Magnesite & Talc Mine",
      "district": "Dolakha",
      "suite": "central_industrial_iron",
      "expected_region_id": "central_dolakha_sindhupalchok",
      "lat": 27.7089,
      "lon": 85.9420,
      "mineral_system": "mg_carbonate_talc",
      "deposit_style": "hard_rock",
      "commodities": "Magnesite, Talc",
      "source": "Published Geological Survey / Mindat"
    }
  ]
}
```

| Field | Required | Description |
| :--- | :---: | :--- |
| `locality_id` | Yes | Unique lowercase identifier for the deposit/occurrence. |
| `name` | Yes | Human-readable locality name shown in the blind audit table. |
| `district` | No | Administrative sub-unit label. |
| `suite` | No | Named benchmark group selected via `mineral-validate --suite <suite>` (or `all`). |
| `expected_region_id` | Yes | Must match the `corridor_id` whose frozen `rasters/<corridor_id>.npz` covers this site. |
| `lat`, `lon` | Yes | WGS 84 decimal coordinates of the published occurrence. |
| `mineral_system` | Yes | One of the 4 track IDs (`pegmatite_leucogranite`, `hydrothermal_alteration`, `mg_carbonate_talc`, `stratiform_iron`). |
| `deposit_style` | No | `"hard_rock"` (default) or `"placer"`. Separated in aggregate metrics because alluvial placers sit on transported river gravel that Gate 4 deliberately rejects. |
| `commodities`, `source` | No | Citation metadata for audit traceability. |

--------------------------------------------------------------------------------

## 3. Add Your Own Region in 5 Minutes

1.  **Copy a starter config:**

    ```bash
    cp configs/atacama.json configs/my_region.json
    ```
2.  **Set `region_id`, `name`, `ui_title`, and `country_iso3`** (or set
    `"country_iso3": null` for cross-border regions).
3.  **Define 1–2 corridors** with `[lon_min, lat_min, lon_max, lat_max]`
    bounding boxes (~0.5° × 0.5° is a great starting size).
4.  **Pick your local dry-season windows** in `seasons`:

    -   *Northern Hemisphere arid/temperate (e.g., Western US, Alps, Andes
        North):* Jul–Oct primary/secondary.
    -   *South Asian monsoon belts (e.g., Himalaya):* Oct–Nov primary/secondary.
    -   *Southern Hemisphere arid/Andean belts (e.g., Chile, Peru, Western
        Australia):* Apr–Jun or Sep–Nov.
5.  **Run a fast smoke test** at 240 m coarse spacing:

    ```bash
    mineral-discover \
      --region-config configs/my_region.json \
      --corridors all \
      --tracks all4 \
      --coarse-pixel-size-m 240 \
      --candidates-per-track 2 \
      --output-dir ./out/my_region_smoke
    ```
6.  **Inspect results interactively:**

    ```bash
    mineral-serve \
      --output-dir ./out/my_region_smoke \
      --region-config configs/my_region.json \
      --port 8765
    ```
