# Methodology, Physical Gates, and Known Limits

This document summarizes the first-principles remote sensing physics,
parameter-free scoring equations, 6-gate falsification criteria, and empirical
observability limits implemented in `mineral_discovery`.

--------------------------------------------------------------------------------

## 1. Parameter-Free Physical Scoring

Every prospectivity layer avoids hand-tuned linear weights and region-specific
training sets:

1.  **Hard Bare-Rock Observability Gate (`physics/spectral.py`):**
    -   Excludes Sentinel-2 SCL classes `{0: NoData, 1: Saturated, 3:
        CloudShadow, 6: Water, 8/9/10: Clouds/Cirrus, 11: Snow/Ice}`.
    -   Enforces physical thresholds: `NDVI < max_ndvi` (`0.18` standard bare
        rock; `0.34` Pass 1 / `0.24` Pass 2 in `--window-mining` mode),
        `NDSI < 0.25`, DEM `slope <= 55°`, solar incidence `cos(i) >= 0.20`, and
        Sentinel-2 Baseline 04/05 dark-pixel clamp (`reflectance > 0.005`).
2.  **Robust Scale-Free Normalization (`normalize_parameter_free`):** Each
    dimensionless physical ratio $x$ is mapped onto $(0, 1)$ over valid
    bare-rock pixels using median and scaled MAD ($\sigma_{\text{MAD}} = 1.4826
    \cdot \text{median}(|x - \tilde{x}|)$): $$r(x) = \frac{1}{2}\left(1 +
    \tanh\left(\frac{\operatorname{clip}((x - \tilde{x}) / \sigma_{\text{MAD}},
    -6, 6)}{2}\right)\right)$$
3.  **Parameter-Free Geometric Mean (`parameter_free_geometric_mean`):**
    Independent physical evidence factors $r_1, \dots, r_k \in [0, 1]$ combine
    as $$S = \left(\prod_{j=1}^{k} r_j\right)^{1/k}$$ A pixel must score
    consistently across spectroscopy, multi-epoch persistence, cross-sensor
    ASTER SWIR/TIR indices (when available), and terrain structure; a single
    noisy band cannot dominate the score.

### Sensor Calibrations

-   **Sentinel-2 L2A:** Element84 STAC radiometric scale/offset applied per
    band; negative/near-zero dark pixels (`<= 0.005`) masked to `NaN` before
    band ratios.
-   **ASTER L1T (2000–2008):** Pre-cryocooler-failure 6-band SWIR (`B4..B9`) and
    5-band TIR (`B10..B14`) calibrated via NASA/METI Abrams (2000) Normal-Gain
    Unit Conversion Coefficients (UCC) to compute Rowan & Mars (2003) Relative
    Band Depths (`RBD5..RBD8`, `aster_mg_shift`) and Ninomiya (2005) thermal
    Quartz (`QI`), Carbonate (`CI`), and Silica (`SI`) indices.
-   **Dual-Frequency SAR (`--enable-sar-fusion`, `physics/sar.py`):**
    -   ALOS-2 PALSAR-2 L-band (23.6 cm): $\gamma^0_{\text{dB}} =
        20\log_{10}(\text{DN}) - 83.0$, masked strictly to JAXA valid land
        (`mask >= 250`) and local incidence `15°–72°`.
    -   Sentinel-1 RTC C-band (5.6 cm): ascending + descending orbits averaged
        to mitigate valley-wall radar shadow.
    -   Combines multi-scale Hessian lineament ridges, Noble/Harris conjugate
        fault-intersection energy $\sqrt{\det(J)/\operatorname{tr}(J)}$, co-pol
        bedrock dominance ($\text{HH} - \text{HV}$), and L-minus-C canopy
        penetration excess.

--------------------------------------------------------------------------------

## 2. Six-Gate Deterministic Physical Falsification

Any `REJECT` verdict on any gate classifies a target as `FALSIFIED_REJECTED`.
Targets with zero rejections and `>= 4` `PASS` gates are classified as
`VERIFIED_CANDIDATE`; remaining non-rejected targets are `PROVISIONAL_TARGET`.

| Gate | Physical Check | `PASS` Criterion | `REJECT` Trigger |
| :--- | :--- | :--- | :--- |
| **G1** | Topographic Shadow & Slope | `slope <= 48°` and `cos(i) >= 0.25` | `slope > 55°` or `cos(i) < 0.18` |
| **G2** | Multi-Epoch Persistence | Both independent epochs bare (`>= 25%`) and `min(z1, z2) >= 1.2` | Bare in both epochs, but anomaly vanishes (`min(z1, z2) < 0.6`) |
| **G3** | Cross-Sensor ASTER SWIR/TIR | Track-consistent ASTER SWIR RBD and TIR `QI`/`CI` | Strong carbonate cliff masquerading as pegmatite (`RBD8 > 1.07` & dominates `Al-OH`/`B-OH`) or barren silicate in Mg-carbonate track |
| **G4** | Bedrock vs. Alluvial Gravel | Hillslope/ridge position (`slope >= 8°` or `TPI >= -8 m`) | Flat valley floor (`slope < 4.5°` and `TPI < -12 m`) |
| **G5** | Outcrop Coherence & SNR | `>= 4` connected 20 m pixels (`>= 1,600 m²`) and local `MAD z >= 2.0` | `< 2` pixels or `MAD z < 1.4` |
| **G6** | NASA EMIT 285-Band & JPL Tetracorder | Sunlit (`VNIR >= 0.065`, `SWIR >= 0.080`), track-specific continuum-removed depth `>= 0.03–0.045` or matching JPL Tetracorder Group 1/2 ID | Sunlit spectrum confirms wrong host rock (e.g., unaltered carbonate on pegmatite/hydrothermal/iron track, or flat spectrum lacking target absorption) |

### Sunlit Continuum Floor & Linear Vegetation Unmixing (Gate 6)

-   **Sunlit Continuum Floor (`emit/spectrum.py`):** In deep topographic shadows
    (`VNIR median < 0.065` or `SWIR median < 0.080`), relative continuum-removed
    band depth $1 - R/C$ amplifies sensor noise and diffuse blue skylight fools
    spectral classifiers. Pixels below the floor—or with absolute reflectance
    drop $< 0.005$—return `0.0` band depth and `WARN` (`is_shadow=True`), and
    `EmitOpendapClient` automatically prefers sunlit pixels inside the `3×3`
    core and rolls over to brighter overpasses when available.
-   **Empirical Linear Red-Edge Vegetation Unmixing:** For partially vegetated
    rock windows (`0.22 < NDVI <= 0.55`), the client extracts a local forest
    canopy endmember from neighboring `NDVI >= 0.60` pixels in the `7×7` EMIT
    patch, estimates canopy fraction $f_{\text{veg}}$ from the linear red-edge
    jump $(R_{780} - R_{680})$, and strips canopy reflectance before measuring
    mineral absorption depths.

--------------------------------------------------------------------------------

## 3. Strictly Blind Ground-Truth Validation

`mineral-validate` evaluates frozen scan rasters (`rasters/*.npz`) and target
reports against published mineral localities without feeding labels back into
detection:

-   **Observability separation:** Reports bare-rock / observable fraction within
    `500 m`, `1 km`, and `2 km` radii separately from ranking metrics so forest
    occlusion is never confused with spectral failure.
-   **Unbiased Pixel-Level ROC-AUC:** Exact Mann-Whitney $U$ statistic with
    average-rank tie handling comparing observable pixels inside deposit radii
    against corridor background pixels `> 5 km` from any known locality.
-   **Matched-Radius Disc Null Distribution:** Compares each deposit's `2 km`
    disc peak and 90th-percentile score against 500 randomly sampled discs of
    the exact same radius in the same corridor, preventing multiple-testing
    inflation from comparing disc maxima against single pixels.
-   **Hard-Rock vs. Placer Stratification:** Evaluates alluvial placers
    separately because Gate 4 intentionally rejects flat valley-floor gravel.

--------------------------------------------------------------------------------

## 4. Known Physical Limits

Users should interpret outputs with three physical boundaries in mind:

1.  **Optical Spectroscopy Requires Exposed Rock:** Even with `--window-mining`,
    continuous closed forest canopy blocks VNIR/SWIR/EMIT wavelengths. In
    heavily forested belts, orbital optical sensors only inspect landslide
    scars, road cuts, cliffs, and river gorges.
2.  **SAR Maps Structure, Not Mineral Chemistry:** L-band (23.6 cm) and C-band
    (5.6 cm) radar penetrate forest canopy to highlight fault intersections and
    steep bedrock roughness, dramatically improving observability—but radar
    cannot distinguish mineralized quartz/hematite veins from barren fractured
    host rock of similar geometry. Sub-canopy SAR targets are therefore emitted
    as `PROVISIONAL_TARGET` leads requiring ground stream-sediment geochemistry
    or airborne geophysics.
3.  **Coarse-Grid Resolution vs. Narrow Outcrops:** At default `180 m` Pass-1
    spacing, narrow quarry benches or veins `< 100 m` wide can be diluted inside
    mixed pixels. Reduce `--coarse-pixel-size-m` (e.g., `60–80 m`) when scanning
    focused corridors for narrow beds or artisanal workings.
