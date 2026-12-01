# RSAbs v2.0

**Reflectance Spectroscopy Absorption Detection, Characterization, and Mineral Identification**

`RSAbs` is a Windows-friendly, open-source Python package for **VSWIR (350 to 2500 nm)** reflectance spectroscopy analysis (e.g., ASD FieldSpec 3, HyMap, and resampled multispectral sensors). It provides an object-oriented workflow (`SpectralAnalyzer`) for spectral preprocessing, sub-band absorption feature parameterization, feature filtering, interactive visualization, and multi-stage mineral identification against embedded **USGS Spectral Library Version 7 (`splib07a`)** lookup tables.

---

## Architecture & Workflow Overview

```mermaid
flowchart LR
    A["Raw or CR Spectra\n(CSV, DataFrame, ndarray)"] --> B["Preprocessing\nSplice Correct • Smooth\nMask • Continuum Remove\nResample"]
    B --> C["Feature Extraction\nfind_peaks + Parabolic Fit\nDepth • FWHM • Asymmetry • Area"]
    C --> D["Feature Filtering\nWavelength • Depth\nFWHM • Prominence • Area"]
    C --> E["Mineral Identification\nStage 1: IDF + Region-Aware Kernel\nStage 2: Group Tie-Breaking\nStage 3: Iterative Residual Scoring"]
    F["Embedded USGS splib07a LUTs\n(CR: 15,546 feats | RAW: 6,768 feats)\n+ Utah Environment Presets"] --> E
    B --> G["Visualization\nsa.plot() & rsabs-viewer"]
    C --> G
    E --> G
```

---

## Installation

`RSAbs` uses PEP 517 packaging via `pyproject.toml` and bundles the compressed USGS `splib07a` lookup tables directly inside `RSAbs/data/`.

**PyPI (pip):**
```bash
pip install RSAbs
```

**Conda (conda-forge):**
```bash
conda install -c conda-forge rsabs
```

**From source (editable/development install):**
```bash
git clone https://github.com/radwinskis/RSAbs.git
cd RSAbs
pip install -e .
```

**Dependencies:** `numpy>=1.24`, `scipy>=1.10`, `pandas>=2.0`, `matplotlib>=3.7` (Python `>=3.9`).

---

## 1. Spectral Preprocessing Methodology (`RSAbs.preprocessing`)

### 1.1 ASD FieldSpec 3 Splice Correction (`splice_correction`)
ASD FieldSpec 3 spectroradiometers use three detectors: VNIR Si (350 to 1000 nm), SWIR1 InGaAs (1001 to 1800 nm), and SWIR2 InGaAs (1801 to 2500 nm). These commonly exhibit step discontinuities at **1000 nm** and **1800 nm** due to fiber-optic bundle geometry and thermal drift (Hueni et al., 2017). Following standard ASD practice:
- **SWIR1 (1001 to 1800 nm)** is treated as the stable reference detector.
- A local linear fit (`fit_bands=5` adjacent SWIR1 bands) extrapolates expected reflectance across each boundary (1000 nm and 1800 nm).
- The offset $\Delta = R_{\text{extrap}} - R_{\text{edge}}$ is applied to the VNIR and SWIR2 segments either as a constant shift (`method="offset"`) or as a linearly tapered VNIR shift (`method="linear"`).

### 1.2 Smoothing & Bad-Band Masking (`smooth_spectra`, `mask_bands`)
- **Smoothing:** Savitzky-Golay polynomial smoothing (Savitzky & Golay, 1964; `window_length=11`, `polyorder=2`), moving average, or 1D Gaussian filtering.
- **Atmospheric Water-Vapor Masking:** Masks or linearly interpolates across standard noisy regions (`1350 to 1420 nm`, `1800 to 1960 nm`, `2420 to 2500 nm`, or custom intervals).

### 1.3 Upper Convex Hull Continuum Removal (`continuum_removal`)
Following Clark & Roush (1984), continuum removal isolates absorption features from background albedo and illumination slope:
- `RSAbs` computes the exact **upper convex hull** $C(\lambda)$ of $(\lambda, R(\lambda))$ in $O(N)$ time using Andrew's monotone chain algorithm (immune to collinearity errors on flat or noisy spectra).
- Continuum-removed reflectance is normalized as:
  $$R_{CR}(\lambda) = \frac{R(\lambda)}{C(\lambda)}$$
- A local linear baseline (`method="linear"`) over a user-defined `window=(start_nm, end_nm)` is also supported.

![Preprocessing and Continuum Removal](docs/figures/fig1_preprocessing.png)

### 1.4 Gaussian SRF Spectral Resampling (`resample_spectra`)
To bridge laboratory spectroscopy and satellite/airborne sensors, `RSAbs` resamples spectra using normalized **Gaussian Spectral Response Functions (SRFs)** parameterized by each target band's center wavelength $\lambda_j$ and Full Width at Half Maximum ($\text{FWHM}_j$, where $\sigma_j = \text{FWHM}_j / (2\sqrt{2\ln 2})$). Built-in presets include **`landsat8`**, **`landsat9`**, **`sentinel2`**, **`aster`**, and **`asd_1nm`**, plus arbitrary custom wavelength and FWHM arrays.

![Gaussian SRF Resampling](docs/figures/fig4_resampling.png)

---

## 2. Absorption Detection & Geometric Parameterization (`RSAbs.features`)

### 2.1 Physical-Unit Peak Detection & Sub-Band Parabolic Refinement
1. **Local Minima Detection:** `scipy.signal.find_peaks(-R)` is parameterized in **physical wavelength units (nm)** (`min_distance_nm=10.0`, `min_width_nm=4.0`, `min_prominence=0.002`) converted dynamically via the spectrum's median sampling interval $\Delta\lambda$, making detection invariant to spectral resolution.
2. **Sub-Band Quadratic Interpolation (`_parabolic_minimum`):** To overcome discrete band-grid quantization, a 3-point parabola $y(\Delta\lambda) = a\,\Delta\lambda^2 + b\,\Delta\lambda + c$ is fit to each minimum and its immediate neighbors $(\lambda_{i-1}, \lambda_i, \lambda_{i+1})$ (Rodger et al., 2012):
   $$\lambda_{\min} = \lambda_i - \frac{b}{2a}, \qquad R_{\min} = a(\lambda_{\min}-\lambda_i)^2 + b(\lambda_{\min}-\lambda_i) + c$$

### 2.2 Depth, Shoulders, FWHM, Area, and Asymmetry
For each detected feature between its flanking shoulders $(\lambda_L, \lambda_R)$ (`left_bases` and `right_bases` from `find_peaks`):
- **Band Depth ($D$):**
  - *Continuum-removed spectra:* $D = 1 - R_{\min}$ (Clark & Roush, 1984).
  - *Normal (non-CR) spectra:* A local linear continuum $C_{\text{loc}}(\lambda)$ is interpolated between $(\lambda_L, R_L)$ and $(\lambda_R, R_R)$, giving $D = 1 - R_{\min} / C_{\text{loc}}(\lambda_{\min})$.
- **Full Width at Half Maximum ($\text{FWHM}$):** Distance $\lambda_{\text{half}, R} - \lambda_{\text{half}, L}$ where the absorption depth profile $d(\lambda) = 1 - R_{\text{loc}}(\lambda)$ crosses $D/2$ on each flank.
- **Integrated Band Area (`area`):** Trapezoidal integral $\int_{\lambda_L}^{\lambda_R} d(\lambda)\,d\lambda$.
- **Normalized Area Asymmetry (`asymmetry`):** Bounded in $[-1, +1]$ following van der Meer (2004):
  $$S = \frac{A_{\text{right}} - A_{\text{left}}}{A_{\text{right}} + A_{\text{left}}}$$
  where $S < 0$ indicates skewness toward shorter wavelengths and $S > 0$ indicates skewness toward longer wavelengths.

![Absorption Feature Geometry](docs/figures/fig2_feature_geometry.png)

---

## 3. Embedded USGS `splib07a` Lookup Tables & Mineral Identification (`RSAbs.library`)

### 3.1 Dual Like-to-Like Lookup Tables
Because continuum removal shifts apparent absorption minima on sloped backgrounds (Clark & Roush, 1984), `RSAbs` embeds **two separate lookup tables** generated from the USGS Spectral Library Version 7 (`splib07a`, Chapter M: Minerals; Kokaly et al., 2017) using `RSAbs`'s own feature extraction pipeline (`scripts/build_usgs_library.py`):
- **`usgs_minerals_lut_cr.csv.gz`**: **15,546 features** across **1,263 spectra** (**224 unique minerals**), extracted after upper convex hull continuum removal.
- **`usgs_minerals_lut_raw.csv.gz`**: **6,768 features** across **1,181 spectra** (**222 unique minerals**), extracted directly from raw reflectance using local-continuum baselines.

`SpectralAnalyzer.identify_minerals()` automatically selects the matching table based on `self.continuum_removed` and emits a `UserWarning` if `continuum_removed=False` is passed on data whose column maxima are pinned near `1.0`.

### 3.2 Multi-Stage Mineral Scoring & Discrimination

#### Stage 1: IDF Specificity Weighting, Region-Aware Distance, & Matching Modes
1. **Why Inverse Mineral Frequency (IDF) Weighting Is Used:**
   In VSWIR spectroscopy, ubiquitous hydroxyl and molecular water bands near ~1400 nm and ~1920 nm occur in more than half of all hydrous minerals as well as adsorbed surface moisture. Without specificity weighting, these deep water bands dominate depth-weighted comparisons and allow unrelated hydrated minerals to outrank diagnostic matches. Across all 224 minerals, each 20 nm wavelength bin receives an IDF weight:
   $$\text{IDF}(\lambda) = \ln\!\left(\frac{N_{\text{minerals}} + 1}{n_{\text{minerals}}(\lambda) + 1}\right) + 0.5$$
   Common bands (~1400 nm, ~1920 nm) receive lower weights, while mineral-diagnostic bands (e.g., 1765 nm alunite, 2165 nm kaolinite, 2265 nm jarosite, 2315 to 2340 nm carbonates) receive higher weights. Each reference feature is weighted by $\text{importance} = \text{depth} \times \text{IDF}(\lambda)$.
2. **Region-Aware Gaussian Wavelength Kernel:**
   Crystal-field absorptions in the VNIR (< 1100 nm) are broad and commonly shift 15 to 40 nm with Fe/Al substitution, whereas vibrational bands in the SWIR (>= 1100 nm) are narrow and typically shift only 5 to 20 nm. `RSAbs` uses greedy 1-to-1 matching within $3\sigma$ with region-specific scales:
   $$s_\lambda(\Delta\lambda) = \exp\!\left(-\frac{1}{2}\left(\frac{\Delta\lambda}{\sigma_{\text{region}}}\right)^2\right), \quad \sigma_{\text{VNIR}} = 20\text{ nm}, \quad \sigma_{\text{SWIR}} = 8\text{ nm}$$
3. **Suite-Completeness & Diagnostic-Presence Rules:**
   - `min_ref_coverage=0.5`: Rejects candidates where fewer than 50% of the reference mineral's expected absorption suite is observed, preventing 10- to 18-band minerals from being identified from only 1 or 2 overlapping bands.
   - `require_top_diagnostic=True`: Requires the mineral's #1 diagnostic band (and at least 2 of its top 3 for >= 3-band minerals) to be matched.
4. **Choosing Between `mode="mixture"` and `mode="pure"`:**
   - **`mode="mixture"` (default):** Evaluates $0.65\,\text{recall}_{\text{ref}} + 0.35\,\text{coverage}_{\text{obs}}$ using wavelength position and IDF weighting only. Use this for natural rocks, soils, lakebed sediments, and dust samples where multiple minerals co-occur: extra bands from co-occurring minerals are not penalized, and overlapping shoulders or grain-size variations do not distort the score through FWHM or depth-ratio penalties.
   - **`mode="pure"`:** Adds FWHM similarity, asymmetry similarity, and relative depth-ratio cosine similarity (`depth_ratio_sim`). Use this when characterizing clean, single-phase laboratory standards or mineral separates where both band positions and band shapes should match the reference spectrum.

#### Stage 2: Literature-Based Mineral-Group Tie-Breaking (`discriminate_groups=True`)
When candidates belong to overlapping mineral groups, targeted rules refine scores:
- **Al-OH Phyllosilicates (`Kaolinite`, `Dickite`, `Illite`, `Muscovite`, `Montmorillonite`):**
  - `~2165 nm` doublet/shoulder separates kaolin-group minerals from illite, muscovite, and montmorillonite (Clark et al., 1990).
  - Secondary `~2348 / 2435 nm` bands separate muscovite and illite from montmorillonite (Clark et al., 1990; Post & Noble, 1993).
  - Hydration ratio $D_{1900}/D_{2200}$ and $\text{FWHM}_{2200}$ separate montmorillonite (> 1.1), illite (0.35 to 1.1, broader FWHM), and muscovite (< 0.35, sharp $\text{FWHM} < 45\text{ nm}$) when `2165 nm` is absent and no hydrated sulfate owns the `1940 nm` band (Post & Noble, 1993; Duke, 1994; Doublier et al., 2010).
- **Carbonates (`Aragonite`, `Dolomite`, `Calcite`):** Discriminated by sub-band $\text{CO}_3^{2-}$ position (< 2318 nm aragonite, 2318 to 2328 nm dolomite, >= 2332 nm calcite; Gaffey, 1986).
- **Fe3+ Oxides & Sulfates (`Hematite`, `Goethite`, `Jarosite`):** Discriminated using the 850 to 960 nm crystal-field band (< 890 nm hematite vs. 895 to 935 nm goethite; Sherman & Waite, 1985) and 2255 to 2275 nm Fe-OH + 905 to 955 nm for jarosite (Swayze et al., 2000), intentionally avoiding the noisy ~400 nm UV/blue edge.
![Demo Spectra Mineral Identification](docs/figures/fig3_demo_minerals.png)
#### Stage 3: Iterative Residual Scoring (`suppress_subsets=True`)
After selecting the highest-scoring mineral (#1), `RSAbs` marks its matched observed bands as **explained** and re-scores all remaining candidates **solely on unexplained bands** (`residual_score >= min_residual_score=0.12`). Secondary candidates whose matched bands are already accounted for by higher-scoring minerals are suppressed, while genuine secondary phases that explain remaining features (e.g., aragonite `2314 nm` or muscovite `2211 nm` alongside gypsum) are retained.

#### Stage 4: Geological Environment Presets (`environment=...`)
To prevent exotic, geologically implausible phases from appearing due to coincidental overlap on weak bands, `identify_minerals()` supports `include_minerals`, `exclude_minerals`, and five built-in depositional and geological environment presets (`ENVIRONMENT_PRESETS`) which will be expanded in the future (currently based on localities present in Utah):

| Environment Preset | Representative Utah Localities | Included Minerals (Matched to USGS `splib07a` LUT) |
| :--- | :--- | :--- |
| **`evaporite_playa`** | Great Salt Lake, Bonneville Salt Flats, Sevier Lake | `Gypsum`, `Anhydrite`, `Bassanite`, `Mirabilite`, `Thenardite`, `Bloedite`, `Epsomite`, `Kieserite`, `Polyhalite`, `Kainite`, `Halite`, `Carnallite`, `Syngenite`, `Aragonite`, `Calcite`, `Dolomite`, `Trona`, `Gaylussite`, `Sodium Bicarbonate`, `Colemanite`, `Ulexite`, `Tincalconite`, `Illite`, `Montmorillonite`, `Hectorite`, `Saponite`, `Nontronite`, `Kaolinite`, `Palygorskite`, `Sepiolite`, `Muscovite`, `Chlorite`, `Quartz`, `Opal`, `Albite`, `Microcline`, `Orthoclase`, `Hematite`, `Goethite`, `Ferrihydrite` |
| **`lacustrine_carbonate`** | Green River Fm, Lake Bonneville Marls, Uinta Basin | `Calcite`, `Dolomite`, `Aragonite`, `Siderite`, `Trona`, `Gaylussite`, `Analcime`, `Illite`, `Kaolinite`, `Montmorillonite`, `Saponite`, `Muscovite`, `Chlorite`, `Corrensite`, `Rectorite`, `Quartz`, `Opal`, `Chert`, `Albite`, `Orthoclase`, `Microcline`, `Gypsum`, `Anhydrite`, `Pyrite`, `Hematite`, `Goethite` |
| **`clastic_redbed`** | Colorado Plateau (Navajo, Wingate, Entrada, Chinle, Lisbon Valley) | `Hematite`, `Nanohematite`, `Goethite`, `Ferrihydrite`, `Lepidocrocite`, `Limonite`, `Maghemite`, `Kaolinite`, `Dickite`, `Illite`, `Montmorillonite`, `Muscovite`, `Chlorite`, `Rectorite`, `Glauconite`, `Quartz`, `Chert`, `Chalcedony`, `Opal`, `Calcite`, `Dolomite`, `Gypsum`, `Anhydrite`, `Barite`, `Albite`, `Microcline`, `Orthoclase`, `Sanidine` |
| **`hydrothermal_alteration`** | Marysvale Volcanic Field, Tintic, Bingham Canyon | `Alunite`, `Alunite K-Na`, `Alunite0.35K + .65Na`, `Alunite0.66K + .34Na`, `Alunite0.73K + .27Na`, `Jarosite`, `Ammonio-Jarosite`, `Copiapite`, `Coquimbite`, `Schwertmannite`, `Gypsum`, `Anhydrite`, `Barite`, `Sulfur`, `Kaolinite`, `Dickite`, `Nacrite`, `Halloysite`, `Pyrophyllite`, `Diaspore`, `Topaz`, `Zunyite`, `Illite`, `Ammonio-Illite/Smect`, `Muscovite`, `Paragonite`, `Montmorillonite`, `Beidellite`, `Buddingtonite`, `Chlorite`, `Clinochlore`, `Epidote`, `Calcite`, `Dolomite`, `Rhodochrosite`, `Quartz`, `Opal`, `Chalcedony`, `Hematite`, `Goethite`, `Lepidocrocite`, `Limonite`, `Pyrite`, `Malachite`, `Azurite`, `Chrysocolla` |
| **`marine_carbonate`** | Wasatch, Oquirrh, Confusion Range, Phosphoria Fm | `Calcite`, `Dolomite`, `Aragonite`, `Siderite`, `Quartz`, `Chert`, `Chalcedony`, `Fluorapatite`, `Hydroxyl-Apatite`, `Chlorapatite`, `Illite`, `Kaolinite`, `Glauconite`, `Muscovite`, `Chlorite`, `Goethite`, `Hematite`, `Pyrite` |



---

## 4. Step-by-Step Usage Guide

### Step 1: Load Spectral Data
Load a CSV/TXT file (with a `Wavelength` column and one column per sample), a `pd.DataFrame`, or a `np.ndarray`. Set `wavelength_unit="micrometer"` if wavelengths are in microns, and set `continuum_removed=True` if your input is already continuum-removed.

```python
from RSAbs import SpectralAnalyzer

# Option A: Raw reflectance CSV (nm)
sa_raw = SpectralAnalyzer("raw_lab_spectra.csv", continuum_removed=False)

# Option B: Already continuum-removed CSV (like the included demo dataset)
sa = SpectralAnalyzer("demo/demo_spectra.csv", continuum_removed=True)
print(f"Loaded {sa.n_samples} samples across {sa.n_bands} bands.")
```

### Step 2: Preprocess Raw Reflectance
Chain preprocessing steps cleanly. Each method returns a new `SpectralAnalyzer` instance without mutating your raw dataset.

```python
sa_cr = (
    sa_raw
    .splice_correct(splice_wavelengths=(1000.0, 1800.0), method="offset")
    .smooth(method="savgol", window_length=11, polyorder=2)
    .mask_bands(interpolate=True)            # bridges 1350-1420, 1800-1960, 2420-2500 nm
    .continuum_remove(method="convex_hull")  # sets continuum_removed=True automatically
)
```

### Step 3: Resample to Satellite or Airborne Sensors
Resample hyperspectral curves to multispectral bandpasses using built-in presets (`"landsat8"`, `"landsat9"`, `"sentinel2"`, `"aster"`, `"asd_1nm"`) or custom wavelengths and FWHMs.

```python
landsat_sa = sa_raw.resample(target="landsat8")
aster_sa = sa_raw.resample(target="aster")
custom_sa = sa_raw.resample(target_wavelengths=[550, 660, 865, 1610, 2200], target_fwhm=20.0)
```

### Step 4: Extract, Summarize, & Filter Absorption Features
Extract all absorption features (`wavelength`, `depth`, `prominence`, `fwhm`, `asymmetry`, `area`, `left_shoulder`, `right_shoulder`, `width_full`), inspect per-sample summaries, or filter by wavelength window and feature size.

```python
# Per-sample summary table
print(sa.summary())

# Full feature table across all samples
features = sa.extract_features(min_depth=0.005, min_prominence=0.002)

# Filter to SWIR Al-OH / Mg-OH / carbonate features (2100 to 2380 nm) with depth >= 2%
swir_feats = sa.filter_features(
    min_wavelength=2100,
    max_wavelength=2380,
    min_depth=0.02,
)
```

### Step 5: Identify Minerals Against USGS `splib07a`
Run open exploration (`environment=None`) or constrain candidates to a Utah geological environment preset, custom whitelist, or blacklist.

```python
from RSAbs import list_environments, list_usgs_minerals

# Inspect available environment presets and all 224 USGS minerals
print(list(list_environments().keys()))

# Recommended for natural samples / mixtures:
minerals = sa.identify_minerals(
    environment="evaporite_playa",
    mode="mixture",
    top_n=3,
)

# Custom whitelist / blacklist example:
custom = sa.identify_minerals(
    include_minerals=["Gypsum", "Aragonite", "Calcite", "Dolomite", "Muscovite"],
    mode="mixture",
)
```

### Step 6: Visualize in Jupyter or Launch the Desktop Viewer
Plot spectra in a Jupyter Notebook with either individual feature minima (`annotation_mode="features"`) or deduplicated mineral diagnostic lines (`annotation_mode="minerals"`), or spin up the interactive desktop viewer.

```python
# Publication-ready plot saved as both .jpg and .svg at 300 DPI
fig, ax = sa.plot(
    annotation_mode="minerals",
    xlim=(380, 2480),
    ylim=(0.45, 1.05),
    x_major_tick=200,
    x_minor_tick=50,
    save_path="outputs/sample_suite",
)

# Spin up the interactive desktop viewer from Python
sa.launch_viewer()
```

Or launch the desktop viewer directly from the command line:
```bash
rsabs-viewer demo/demo_spectra.csv --cr
# or for raw reflectance:
rsabs-viewer path/to/raw_spectra.csv
```

### Backward Compatibility (v0.8.1)
Legacy functional wrappers (`absorptions`, `absorptions_depth`, `seek_absorptions`, `seek_absorptions_depth`) remain available in `RSAbs.compat`.

---

## 5. References

- Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy: Quantitative analysis techniques for remote sensing applications. *Journal of Geophysical Research: Solid Earth*, 89(B7), 6329–6340.
- Clark, R. N., King, T. V. V., Klejwa, M., Swayze, G. A., & Vergo, N. (1990). High spectral resolution reflectance spectroscopy of minerals. *Journal of Geophysical Research: Solid Earth*, 95(B8), 12653–12680.
- Clark, R. N., Swayze, G. A., Livo, K. E., Kokaly, R. F., Sutley, S. J., Dalton, J. B., McDougal, R. R., & Gent, C. A. (2003). Imaging spectroscopy: Earth and planetary remote sensing with the USGS Tetracorder and expert systems. *Journal of Geophysical Research: Planets*, 108(E12), 5131.
- Doublier, M. P., Roache, T., & Potel, S. (2010). Short-wavelength infrared spectroscopy: A new tool to determine illite crystallinity. *European Journal of Mineralogy*, 22(4), 605–618.
- Duke, E. F. (1994). Near infrared spectra of muscovite, Tschermak substitution, and metamorphic reaction progress. *Geology*, 22(7), 621–624.
- Gaffey, S. J. (1986). Spectral reflectance of carbonate minerals in the visible and near infrared (0.35–2.55 microns): Calcite, aragonite, and dolomite. *American Mineralogist*, 71(1–2), 151–162.
- Hueni, A., Damm, A., Kneubuehler, M., Schlaepfer, D., & Schaepman, M. E. (2017). Field and airborne spectroscopy cross validation: Some considerations. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 10(3), 1117–1135.
- Kokaly, R. F., Clark, R. N., Swayze, G. A., Livo, K. E., Hoefen, T. M., Pearson, N. C., Wise, R. A., Benzel, W. M., Lowers, H. A., Driscoll, R. L., & Klein, A. J. (2017). *USGS Spectral Library Version 7* (Data Series 1035). U.S. Geological Survey.
- Post, J. L., & Noble, P. N. (1993). The near-infrared combination band frequencies of dioctahedral smectites, micas, and illites. *Clays and Clay Minerals*, 41(6), 639–644.
- Rodger, A., Laukamp, C., Haest, M., & Cudahy, T. (2012). A simple quadratic method of absorption feature wavelength estimation in continuum removed spectra. *Remote Sensing of Environment*, 118, 273–283.
- Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627–1639.
- Sherman, D. M., & Waite, T. D. (1985). Electronic spectra of Fe3+ oxides and oxide hydroxides in the near IR to near UV. *American Mineralogist*, 70(11–12), 1262–1269.
- Swayze, G. A., Smith, K. S., Clark, R. N., Sutley, S. J., Pearson, R. M., Vance, J. S., Hageman, P. L., Briggs, P. H., Meier, A. L., Singleton, M. J., & Roth, S. (2000). Using imaging spectroscopy to map acidic mine waste. *Environmental Science & Technology*, 34(1), 47–54.
- van der Meer, F. (2004). Analysis of spectral absorption features in hyperspectral imagery. *International Journal of Applied Earth Observation and Geoinformation*, 5(1), 55–68.

---

## License

MIT
