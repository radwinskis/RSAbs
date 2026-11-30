# RSAbs v2.0

**Reflectance Spectroscopy Absorption Detection, Characterization, and Mineral Identification**

`RSAbs` is a Python package for VSWIR (350–2500 nm) reflectance spectroscopy analysis (e.g., ASD FieldSpec 3, HyMap, and resampled multispectral sensors). It provides an object-oriented workflow for spectral preprocessing, accurate sub-band absorption feature parameterization, feature filtering, and mineral identification against an embedded **USGS Spectral Library Version 7 (`splib07a`) Minerals** lookup table.

---

## Key Features

1. **Class-Based Workflow (`SpectralAnalyzer` / `RSAbs`)**: Load a CSV, `pd.DataFrame`, or `np.ndarray` once (in `nm` or `um`), then chain preprocessing, feature extraction, filtering, and mineral identification.
2. **Preprocessing (`RSAbs.preprocessing`)**:
   - **ASD FieldSpec 3 Splice Correction** (`splice_correct`): removes detector step jumps at 1000 nm and 1800 nm referenced to SWIR1.
   - **Continuum Removal** (`continuum_remove`): upper convex hull continuum removal (Clark & Roush, 1984) or local linear continuum removal.
   - **Smoothing** (`smooth`): Savitzky-Golay, moving average, or Gaussian filtering.
   - **Band Masking** (`mask_bands`): mask or interpolate across atmospheric water-vapor regions (1350–1420, 1800–1960, 2420–2500 nm).
   - **Spectral Resampling** (`resample`): Gaussian SRF resampling to `landsat8`, `landsat9`, `sentinel2`, `aster`, `asd_1nm`, or custom wavelength/FWHM grids.
3. **Accurate Feature Parameterization (`RSAbs.features`)**:
   - **Sub-band wavelength minimum** via 3-point parabolic interpolation (Rodger et al., 2012).
   - **Depth** relative to continuum (`1 - R_min` for continuum-removed data; local-continuum depth for normal reflectance).
   - **FWHM**, **asymmetry** (van der Meer, 2004), **integrated band area**, **left/right shoulders**, **full width**, and **prominence**.
   - **Flexible Filtering** (`filter_features`): filter by wavelength range(s), depth, prominence, FWHM, area, or sample.
4. **Embedded USGS Mineral Identification (`RSAbs.library`)**:
   - Built-in lookup table (`RSAbs/data/usgs_minerals_lut.csv.gz`) generated from 1,263 VSWIR mineral spectra (224 unique minerals) in USGS `splib07a`.
   - Weighted multi-feature matching (wavelength proximity, depth weighting, FWHM, asymmetry) via `identify_minerals()`.
   - Supports building custom lookup tables with `build_library_from_spectra()`.
5. **Visualization & Interactive Viewer (`RSAbs.visualization`, `RSAbs.viewer`)**:
   - Jupyter-friendly `sa.plot(...)` with color-coded multi-spectra plotting, customizable bounds/ticks, `.jpg` + `.svg` (300 DPI) export, and `annotation_mode="features"` or `annotation_mode="minerals"` (deduplicated mineral diagnostic lines across multi-sample plots).
   - Standalone interactive desktop viewer via `sa.launch_viewer()`, `python -m RSAbs.viewer`, or the `rsabs-viewer` CLI command.
6. **Backward Compatibility (`RSAbs.compat`)**:
   - Preserves `absorptions`, `absorptions_depth`, `seek_absorptions`, and `seek_absorptions_depth` from v0.8.1.

---

## Installation

```bash
pip install -e .
```

---

## Quick Start

```python
from RSAbs import SpectralAnalyzer

# 1. Load reflectance spectra (CSV with a Wavelength column, or DataFrame + wavelengths)
sa = SpectralAnalyzer("demo/demo_spectra.csv", continuum_removed=True)

# Or for raw ASD FieldSpec 3 reflectance:
# sa = (
#     SpectralAnalyzer("raw_asd.csv", continuum_removed=False)
#     .splice_correct()
#     .smooth(method="savgol", window_length=11)
#     .continuum_remove()
# )

# 2. Extract all absorption features (wavelength, depth, FWHM, asymmetry, area, shoulders)
features = sa.extract_features(min_depth=0.01)

# 3. Filter features to a specific diagnostic window (e.g., 2100-2350 nm Al-OH / Mg-OH / carbonate)
swir_features = sa.filter_features(min_wavelength=2100, max_wavelength=2350, min_depth=0.02)

# 4. Identify candidate minerals against the embedded USGS splib07a Minerals lookup table
minerals = sa.identify_minerals(top_n=3)
print(minerals)

# 5. Resample to Landsat 8 OLI or ASTER bandpasses
landsat_sa = sa.resample(target="landsat8")
```

---

## Rebuilding the USGS Lookup Table

To regenerate `RSAbs/data/usgs_minerals_lut.csv.gz` from USGS `splib07a`:

```bash
python scripts/build_usgs_library.py
```

---

## License

MIT
