"""Embedded USGS Spectral Library v7 mineral lookup tables and matching engine.

Provides dual continuum-removed and non-continuum-removed lookup tables
derived from the USGS Spectral Library Version 7 (``splib07a``; Kokaly et al.,
2017), along with region-aware, IDF-weighted mineral identification for both
multi-mineral mixtures and pure mineral standards.

References:
    Clark, R. N., Swayze, G. A., Livo, K. E., Kokaly, R. F., Sutley, S. J.,
    Dalton, J. B., McDougal, R. R., & Gent, C. A. (2003). Imaging spectroscopy:
    Earth and planetary remote sensing with the USGS Tetracorder and expert
    systems. *Journal of Geophysical Research: Planets*, 108(E12), 5131.

    Kokaly, R. F., Clark, R. N., Swayze, G. A., Livo, K. E., Hoefen, T. M.,
    Pearson, N. C., Wise, R. A., Benzel, W. M., Lowers, H. A., Driscoll, R. L.,
    & Klein, A. J. (2017). *USGS Spectral Library Version 7* (Data Series 1035).
    U.S. Geological Survey.
"""

from pathlib import Path
import numpy as np
import pandas as pd


_DATA_DIR = Path(__file__).resolve().parent / "data"
_CR_LUT_PATH = _DATA_DIR / "usgs_minerals_lut_cr.csv.gz"
_RAW_LUT_PATH = _DATA_DIR / "usgs_minerals_lut_raw.csv.gz"
_IDF_CACHE = {}

ADSORBED_WATER_WINDOWS = ((1370.0, 1460.0), (1870.0, 1960.0))

# Anhydrous minerals (excluding Fe-silicates such as pyroxenes/olivines that can
# exhibit real crystal-field bands near ~1800-2000 nm) where ~1400/1900 nm lab
# absorptions reflect adsorbed moisture or fluid inclusions rather than structure.
ANHYDROUS_MINERALS = frozenset(
    {
        "aragonite", "calcite", "dolomite", "siderite", "magnesite",
        "rhodochrosite", "strontianite", "witherite", "cerussite",
        "anhydrite", "barite", "celestite", "anglesite", "thenardite",
        "halite", "sylvite", "fluorite",
        "quartz", "albite", "microcline", "orthoclase", "sanidine",
        "anorthite", "oligoclase", "andesine", "labradorite", "bytownite",
        "hematite", "nanohematite", "magnetite", "maghemite", "ilmenite",
        "rutile", "corundum", "chromite", "pyrite", "galena", "sphalerite",
        "chalcopyrite", "molybdenite",
    }
)

# Literature-documented VSWIR-transparent / featureless minerals (Hunt, 1977;
# Clark et al., 1990, 2003; Kokaly et al., 2017) lacking diagnostic VSWIR
# electronic or vibrational bands.
VSWIR_TRANSPARENT_MINERALS = frozenset(
    {
        "albite", "andesine", "anhydrite", "anorthite", "arsenopyrite",
        "barite", "bytownite", "carbon black", "cassiterite", "celestite",
        "chalcedony", "chalcopyrite", "chromite", "corundum", "galena",
        "halite", "ilmenite", "labradorite", "magnetite", "microcline",
        "nepheline", "oligoclase", "orthoclase", "perthite", "pyrite",
        "pyrrhotite", "quartz", "rutile", "sphalerite", "thenardite",
    }
)

# Canonical parent mineral normalization for compositional / REE / Fe-Mg sub-species
PARENT_MINERAL_MAP = {
    "alunite k-na": "Alunite",
    "alunite0.35k + .65na": "Alunite",
    "alunite0.66k + .34na": "Alunite",
    "alunite0.73k + .27na": "Alunite",
    "clinochlore fe": "Clinochlore",
    "fluorapatite ree": "Fluorapatite",
    "hornblende fe": "Hornblende",
    "hornblende mg": "Hornblende",
    "monazite ree": "Monazite",
}


def _resolve_bad_bands(bad_bands):
    """Resolve ``bad_bands`` ('default', None, or intervals) to tuple of pairs."""
    if bad_bands is None:
        return None
    if isinstance(bad_bands, str):
        if bad_bands.lower() == "default":
            from .preprocessing import DEFAULT_BAD_BANDS

            return tuple((float(lo), float(hi)) for lo, hi in DEFAULT_BAD_BANDS)
        raise ValueError("bad_bands string must be 'default'.")
    return tuple((float(lo), float(hi)) for lo, hi in bad_bands)


def _apply_reference_priors(lib_df, bad_bands=None, downweight_anhydrous_water=True):
    """Filter masked bad bands and down-weight adsorbed H2O on anhydrous LUT rows."""
    out = lib_df.copy()
    if "spectrum_id" in out.columns:
        orig_counts = out.groupby("spectrum_id")["wavelength"].transform("count")
    else:
        orig_counts = pd.Series(len(out), index=out.index)
    out["_n_orig"] = orig_counts

    resolved_bad = _resolve_bad_bands(bad_bands)
    if resolved_bad:
        w = out["wavelength"].to_numpy(dtype=float)
        keep = np.ones(len(out), dtype=bool)
        for lo, hi in resolved_bad:
            keep &= ~((w >= lo) & (w <= hi))
        out = out[keep].copy()

    if out.empty:
        out["_diag_mult"] = np.empty(0, dtype=float)
        out["_exp_min_cap"] = np.empty(0, dtype=np.int32)
        return out

    if resolved_bad and "spectrum_id" in out.columns:
        after_counts = out.groupby("spectrum_id")["wavelength"].transform("count")
        masked_down = (out["_n_orig"] >= 3) & (after_counts < 3)
        out["_exp_min_cap"] = np.where(
            masked_down, np.maximum(2, after_counts), 3
        ).astype(np.int32)
    else:
        out["_exp_min_cap"] = np.int32(3)

    mult = np.ones(len(out), dtype=float)
    if downweight_anhydrous_water:
        w = out["wavelength"].to_numpy(dtype=float)
        is_anhyd = out["mineral"].str.lower().isin(ANHYDROUS_MINERALS).to_numpy()
        in_h2o = np.zeros(len(out), dtype=bool)
        for lo, hi in ADSORBED_WATER_WINDOWS:
            in_h2o |= (w >= lo) & (w <= hi)
        mult[is_anhyd & in_h2o] = 0.05
    out["_diag_mult"] = mult
    return out


# Literature-grounded mineral assemblages for representative Utah depositional
# and geological environments (all names match USGS splib07a LUT entries).
ENVIRONMENT_PRESETS = {
    "evaporite_playa": [
        # Closed-basin lacustrine & playa evaporites (Great Salt Lake, Bonneville Salt Flats)
        "Gypsum", "Anhydrite", "Bassanite", "Mirabilite", "Thenardite", "Bloedite",
        "Epsomite", "Kieserite", "Polyhalite", "Kainite", "Halite", "Carnallite",
        "Syngenite", "Aragonite", "Calcite", "Dolomite", "Trona", "Gaylussite",
        "Sodium Bicarbonate", "Colemanite", "Ulexite", "Tincalconite",
        "Illite", "Montmorillonite", "Hectorite", "Saponite", "Nontronite",
        "Kaolinite", "Palygorskite", "Sepiolite", "Muscovite", "Chlorite",
        "Quartz", "Opal", "Albite", "Microcline", "Orthoclase",
        "Hematite", "Goethite", "Ferrihydrite",
    ],
    "lacustrine_carbonate": [
        # Alkaline/saline lake & marlstone basins (Green River Fm, Lake Bonneville marls)
        "Calcite", "Dolomite", "Aragonite", "Siderite", "Trona", "Gaylussite",
        "Analcime", "Illite", "Kaolinite", "Montmorillonite", "Saponite",
        "Muscovite", "Chlorite", "Corrensite", "Rectorite", "Quartz", "Opal",
        "Chert", "Albite", "Orthoclase", "Microcline", "Gypsum", "Anhydrite",
        "Pyrite", "Hematite", "Goethite",
    ],
    "clastic_redbed": [
        # Continental fluvial/aeolian redbeds & bleached zones (Colorado Plateau)
        "Hematite", "Nanohematite", "Goethite", "Ferrihydrite", "Lepidocrocite",
        "Limonite", "Maghemite", "Kaolinite", "Dickite", "Illite", "Montmorillonite",
        "Muscovite", "Chlorite", "Rectorite", "Glauconite", "Quartz", "Chert",
        "Chalcedony", "Opal", "Calcite", "Dolomite", "Gypsum", "Anhydrite",
        "Barite", "Albite", "Microcline", "Orthoclase", "Sanidine",
    ],
    "hydrothermal_alteration": [
        # Acid-sulfate, argillic, propylitic & gossan systems (Marysvale, Tintic, Bingham)
        "Alunite", "Alunite K-Na", "Alunite0.35K + .65Na", "Alunite0.66K + .34Na",
        "Alunite0.73K + .27Na", "Jarosite", "Ammonio-Jarosite", "Copiapite",
        "Coquimbite", "Schwertmannite", "Gypsum", "Anhydrite", "Barite", "Sulfur",
        "Kaolinite", "Dickite", "Nacrite", "Halloysite", "Pyrophyllite",
        "Diaspore", "Topaz", "Zunyite", "Illite", "Ammonio-Illite/Smect",
        "Muscovite", "Paragonite", "Montmorillonite", "Beidellite", "Buddingtonite",
        "Chlorite", "Clinochlore", "Epidote", "Calcite", "Dolomite", "Rhodochrosite",
        "Quartz", "Opal", "Chalcedony", "Hematite", "Goethite", "Lepidocrocite",
        "Limonite", "Pyrite", "Malachite", "Azurite", "Chrysocolla",
    ],
    "marine_carbonate": [
        # Paleozoic/Mesozoic marine limestones, dolostones, chert & phosphorite
        "Calcite", "Dolomite", "Aragonite", "Siderite", "Quartz", "Chert",
        "Chalcedony", "Fluorapatite", "Hydroxyl-Apatite", "Chlorapatite",
        "Illite", "Kaolinite", "Glauconite", "Muscovite", "Chlorite",
        "Goethite", "Hematite", "Pyrite",
    ],
}


def list_environments():
    """Return built-in Utah geological environment presets and their mineral lists.

    Available presets (all mineral names match USGS ``splib07a`` LUT entries):
        - ``'evaporite_playa'``: Closed-basin lacustrine & playa systems
          (Great Salt Lake, Bonneville Salt Flats, Sevier Lake). Includes
          Gypsum, Anhydrite, Bassanite, Mirabilite, Thenardite, Bloedite,
          Epsomite, Kieserite, Polyhalite, Kainite, Halite, Carnallite,
          Syngenite, Aragonite, Calcite, Dolomite, Trona, Gaylussite,
          Sodium Bicarbonate, Colemanite, Ulexite, Tincalconite, Illite,
          Montmorillonite, Hectorite, Saponite, Nontronite, Kaolinite,
          Palygorskite, Sepiolite, Muscovite, Chlorite, Quartz, Opal, Albite,
          Microcline, Orthoclase, Hematite, Goethite, Ferrihydrite.
        - ``'lacustrine_carbonate'``: Alkaline/saline lake & marlstone basins
          (Green River Fm, Lake Bonneville marls). Includes Calcite, Dolomite,
          Aragonite, Siderite, Trona, Gaylussite, Analcime, Illite, Kaolinite,
          Montmorillonite, Saponite, Muscovite, Chlorite, Corrensite,
          Rectorite, Quartz, Opal, Chert, Albite, Orthoclase, Microcline,
          Gypsum, Anhydrite, Pyrite, Hematite, Goethite.
        - ``'clastic_redbed'``: Continental fluvial/aeolian redbeds & bleached
          zones (Colorado Plateau). Includes Hematite, Nanohematite, Goethite,
          Ferrihydrite, Lepidocrocite, Limonite, Maghemite, Kaolinite, Dickite,
          Illite, Montmorillonite, Muscovite, Chlorite, Rectorite, Glauconite,
          Quartz, Chert, Chalcedony, Opal, Calcite, Dolomite, Gypsum,
          Anhydrite, Barite, Albite, Microcline, Orthoclase, Sanidine.
        - ``'hydrothermal_alteration'``: Acid-sulfate, argillic, propylitic &
          gossan systems (Marysvale, Tintic, Bingham). Includes Alunite (K/Na
          series), Jarosite, Ammonio-Jarosite, Copiapite, Coquimbite,
          Schwertmannite, Gypsum, Anhydrite, Barite, Sulfur, Kaolinite,
          Dickite, Nacrite, Halloysite, Pyrophyllite, Diaspore, Topaz, Zunyite,
          Illite, Ammonio-Illite/Smect, Muscovite, Paragonite, Montmorillonite,
          Beidellite, Buddingtonite, Chlorite, Clinochlore, Epidote, Calcite,
          Dolomite, Rhodochrosite, Quartz, Opal, Chalcedony, Hematite,
          Goethite, Lepidocrocite, Limonite, Pyrite, Malachite, Azurite,
          Chrysocolla.
        - ``'marine_carbonate'``: Paleozoic/Mesozoic limestones, dolostones &
          phosphorites. Includes Calcite, Dolomite, Aragonite, Siderite,
          Quartz, Chert, Chalcedony, Fluorapatite, Hydroxyl-Apatite,
          Chlorapatite, Illite, Kaolinite, Glauconite, Muscovite, Chlorite,
          Goethite, Hematite, Pyrite.

    Returns:
        dict[str, list[str]]: Mapping from environment name to mineral names.
    """
    return {k: list(v) for k, v in ENVIRONMENT_PRESETS.items()}


def list_usgs_minerals(continuum_removed=True):
    """Return sorted list of all unique mineral names in the embedded USGS LUT.

    Args:
        continuum_removed: Whether to inspect the continuum-removed or raw LUT.

    Returns:
        list[str]: Sorted unique mineral names.
    """
    lib = load_usgs_library(continuum_removed=continuum_removed)
    return sorted(lib["mineral"].unique().tolist())


def load_usgs_library(continuum_removed=True, path=None):
    """Load the embedded USGS Spectral Library v7 (splib07a) Minerals LUT.

    Selects either the continuum-removed or non-continuum-removed reference
    feature table to ensure strictly like-to-like spectral comparisons
    (Clark & Roush, 1984; Kokaly et al., 2017).

    Args:
        continuum_removed: If True, loads ``usgs_minerals_lut_cr.csv.gz``.
            If False, loads ``usgs_minerals_lut_raw.csv.gz``.
        path: Optional path to a custom lookup table (``.csv`` or ``.csv.gz``).
            Overrides ``continuum_removed`` when provided.

    Returns:
        pd.DataFrame: Reference mineral absorption feature lookup table.

    Raises:
        FileNotFoundError: If the target lookup table file does not exist.
    """
    if path is not None:
        target = Path(path)
    else:
        target = _CR_LUT_PATH if continuum_removed else _RAW_LUT_PATH

    if not target.exists():
        raise FileNotFoundError(
            f"Mineral lookup table not found at {target}. "
            "Run scripts/build_usgs_library.py to generate it."
        )
    return pd.read_csv(target)


def build_library_from_spectra(
    spectra_df,
    wavelengths,
    mineral_names=None,
    continuum_removed=False,
    min_depth=0.01,
    min_prominence=0.005,
    wavelength_range=(380.0, 2480.0),
):
    """Build a mineral feature lookup table from a custom spectral library.

    Args:
        spectra_df: DataFrame of reference spectra with spectrum IDs as columns.
        wavelengths: 1D array-like of wavelengths in nanometers.
        mineral_names: Optional dict mapping spectrum column names to clean
            mineral names, or list matching ``spectra_df.columns``. Defaults to
            column names.
        continuum_removed: Whether ``spectra_df`` is already continuum-removed.
            If False, upper convex hull continuum removal is applied first.
        min_depth: Minimum absorption depth (0-1) required to retain a feature.
        min_prominence: Minimum peak prominence for feature detection.
        wavelength_range: Optional ``(min_nm, max_nm)`` range to retain.

    Returns:
        pd.DataFrame: Lookup table formatted for :func:`identify_minerals`.
    """
    from .features import extract_features, filter_features
    from .preprocessing import continuum_removal

    wvl = np.asarray(wavelengths, dtype=float).flatten()
    if not continuum_removed:
        cr_df, _ = continuum_removal(spectra_df, wvl, method="convex_hull")
    else:
        cr_df = spectra_df

    feats = extract_features(
        cr_df,
        wvl,
        continuum_removed=True,
        min_depth=min_depth,
        min_prominence=min_prominence,
    )
    if wavelength_range is not None:
        feats = filter_features(
            feats,
            min_wavelength=wavelength_range[0],
            max_wavelength=wavelength_range[1],
        )

    if feats.empty:
        return pd.DataFrame(
            columns=[
                "mineral",
                "spectrum_id",
                "wavelength",
                "depth",
                "fwhm",
                "asymmetry",
                "area",
                "rank",
                "n_features",
            ]
        )

    if isinstance(mineral_names, dict):
        name_map = mineral_names
    elif mineral_names is not None:
        name_map = dict(zip(spectra_df.columns, mineral_names))
    else:
        name_map = {c: str(c) for c in spectra_df.columns}

    feats = feats.rename(columns={"sample": "spectrum_id"})
    feats["mineral"] = feats["spectrum_id"].map(lambda s: name_map.get(s, str(s)))
    feats = feats.sort_values(["spectrum_id", "depth"], ascending=[True, False])
    feats["rank"] = feats.groupby("spectrum_id").cumcount() + 1
    feats["n_features"] = feats.groupby("spectrum_id")["wavelength"].transform("count")

    cols = [
        "mineral",
        "spectrum_id",
        "wavelength",
        "depth",
        "fwhm",
        "asymmetry",
        "area",
        "rank",
        "n_features",
    ]
    return feats[cols].reset_index(drop=True)


def _compute_idf_weights(lib_df, bin_width_nm=20.0):
    """Compute Inverse Mineral Frequency (IDF) specificity weights per bin.

    Args:
        lib_df: Reference mineral lookup table.
        bin_width_nm: Wavelength bin width (nm) for mineral frequency counting.

    Returns:
        tuple[dict[int, float], float]: ``(idf_by_bin, bin_width_nm)``.
    """
    n_minerals = max(1, int(lib_df["mineral"].nunique()))
    bins = np.floor(lib_df["wavelength"].to_numpy(dtype=float) / bin_width_nm).astype(int)
    tmp = pd.DataFrame({"bin": bins, "mineral": lib_df["mineral"].to_numpy()})
    df_per_bin = tmp.groupby("bin")["mineral"].nunique().to_dict()

    idf_map = {}
    for b, cnt in df_per_bin.items():
        idf_map[int(b)] = float(np.log((n_minerals + 1.0) / (cnt + 1.0)) + 0.5)
    return idf_map, bin_width_nm


def _get_idf_for_wavelengths(wavelengths, idf_map, bin_width_nm):
    bins = np.floor(np.asarray(wavelengths, dtype=float) / bin_width_nm).astype(int)
    return np.array([idf_map.get(int(b), 1.0) for b in bins], dtype=float)


def _region_sigma(wavelength_nm, sigma_vnir, sigma_swir, vnir_swir_split_nm=1100.0):
    """Return Gaussian distance scale (nm) for VNIR electronic vs SWIR vibrational bands."""
    return sigma_vnir if wavelength_nm < vnir_swir_split_nm else sigma_swir


def _score_spectrum_against_reference(
    obs_df,
    ref_df,
    mode,
    sigma_vnir,
    sigma_swir,
    idf_map,
    bin_width_nm,
    min_ref_coverage=0.5,
    require_top_diagnostic=True,
):
    """Score an observed spectrum's features against one reference spectrum."""
    obs_w = obs_df["wavelength"].to_numpy(dtype=float)
    obs_d = obs_df["depth"].to_numpy(dtype=float)
    obs_fwhm = obs_df["fwhm"].to_numpy(dtype=float)
    obs_asym = obs_df["asymmetry"].to_numpy(dtype=float)

    ref_w = ref_df["wavelength"].to_numpy(dtype=float)
    ref_d = ref_df["depth"].to_numpy(dtype=float)
    ref_fwhm = ref_df["fwhm"].to_numpy(dtype=float)
    ref_asym = ref_df["asymmetry"].to_numpy(dtype=float)

    obs_idf = _get_idf_for_wavelengths(obs_w, idf_map, bin_width_nm)
    ref_idf = _get_idf_for_wavelengths(ref_w, idf_map, bin_width_nm)

    obs_imp = obs_d * obs_idf
    ref_mult = (
        ref_df["_diag_mult"].to_numpy(dtype=float)
        if "_diag_mult" in ref_df.columns
        else np.ones(len(ref_w), dtype=float)
    )
    ref_imp = ref_d * ref_idf
    ref_diag_imp = ref_imp * ref_mult
    obs_weights = obs_imp / max(obs_imp.sum(), 1e-12)
    ref_weights = ref_imp / max(ref_imp.sum(), 1e-12)

    diff = np.abs(ref_w[:, None] - obs_w[None, :])

    matched_ref = 0.0
    matched_obs_idx = {}
    matched_pairs = []
    matched_wvls = []

    ref_order = np.argsort(-ref_diag_imp)
    used_obs = set()

    for r_i in ref_order:
        sigma = max(_region_sigma(ref_w[r_i], sigma_vnir, sigma_swir), 1e-6)
        max_dist = 3.0 * sigma
        candidates = np.where(diff[r_i] <= max_dist)[0]
        avail = [c for c in candidates if c not in used_obs]
        if not avail:
            continue
        best_o = min(avail, key=lambda c: diff[r_i, c])
        used_obs.add(best_o)

        dw = diff[r_i, best_o]
        s_wvl = float(np.exp(-0.5 * (dw / sigma) ** 2))

        if mode == "mixture":
            q = s_wvl
        else:
            fwhm_scale = max(15.0, 0.5 * ref_fwhm[r_i])
            s_fwhm = float(
                np.exp(-0.5 * ((obs_fwhm[best_o] - ref_fwhm[r_i]) / fwhm_scale) ** 2)
            )
            s_asym = float(max(0.0, 1.0 - 0.5 * abs(obs_asym[best_o] - ref_asym[r_i])))
            q = 0.65 * s_wvl + 0.25 * s_fwhm + 0.10 * s_asym

        matched_ref += ref_weights[r_i] * q
        matched_obs_idx[best_o] = q
        matched_pairs.append((r_i, best_o))
        matched_wvls.append(round(float(obs_w[best_o]), 1))

    n_matched = len(matched_obs_idx)
    if n_matched == 0:
        return 0.0, 0, [], 0.0, [], []

    # Suite-completeness check: require at least min_ref_coverage of reference bands
    if n_matched / max(1, len(ref_w)) < min_ref_coverage:
        return 0.0, 0, [], 0.0, [], []

    # Diagnostic-presence check: strongest diagnostic band must be present, and
    # for >=3-feature minerals, at least 2 of the top 3 diagnostic bands.
    matched_ref_set = {r_i for r_i, _ in matched_pairs}
    if require_top_diagnostic:
        if ref_order[0] not in matched_ref_set:
            return 0.0, 0, [], 0.0, [], []
        if len(ref_order) >= 3:
            top3_hits = sum(1 for idx in ref_order[:3] if idx in matched_ref_set)
            if top3_hits < 2:
                return 0.0, 0, [], 0.0, [], []

    if n_matched >= 2:
        r_vec = np.array([ref_d[r_i] for r_i, _ in matched_pairs], dtype=float)
        o_vec = np.array([obs_d[o_i] for _, o_i in matched_pairs], dtype=float)
        denom = np.linalg.norm(r_vec) * np.linalg.norm(o_vec)
        depth_ratio_sim = float(np.dot(r_vec, o_vec) / denom) if denom > 1e-12 else 1.0
    else:
        depth_ratio_sim = 1.0

    matched_obs = sum(obs_weights[o_i] * q for o_i, q in matched_obs_idx.items())

    if mode == "mixture":
        # IDF-weighted reference recall (65%) + observed-depth coverage (35%)
        # so 3-band trace minerals do not outrank 7-8 band diagnostic matches,
        # without penalizing mixtures via shape or depth-ratio constraints.
        score = 0.65 * matched_ref + 0.35 * matched_obs
    else:
        score = 0.55 * matched_ref + 0.30 * matched_obs + 0.15 * depth_ratio_sim

        matched_ref_set = {r_i for r_i, _ in matched_pairs}
        top1_missing = ref_order[0] not in matched_ref_set
        top2_missing = len(ref_order) > 1 and (ref_order[1] not in matched_ref_set)
        if top1_missing and top2_missing:
            score *= 0.45
        elif top1_missing:
            score *= 0.65

    # Guard against 1- or 2-feature coincidental matches on multi-feature spectra
    # without penalizing minerals whose >=3 bands were reduced by bad_bands.
    n_obs = len(obs_w)
    ref_cap = (
        int(ref_df["_exp_min_cap"].iloc[0])
        if "_exp_min_cap" in ref_df.columns and len(ref_df) > 0
        else 3
    )
    expected_min_matches = min(3, n_obs, ref_cap)
    if n_matched < expected_min_matches:
        score *= n_matched / expected_min_matches

    diag_wvls = [round(float(ref_w[r_i]), 1) for r_i in ref_order[:3]]
    pair_details = [
        (int(o_i), float(ref_weights[r_i] * q), float(obs_weights[o_i] * q))
        for (r_i, o_i), q in zip(
            matched_pairs,
            [
                float(np.exp(-0.5 * (diff[r_i, o_i] / max(_region_sigma(ref_w[r_i], sigma_vnir, sigma_swir), 1e-6)) ** 2))
                if mode == "mixture"
                else (
                    0.65 * float(np.exp(-0.5 * (diff[r_i, o_i] / max(_region_sigma(ref_w[r_i], sigma_vnir, sigma_swir), 1e-6)) ** 2))
                    + 0.25 * float(np.exp(-0.5 * ((obs_fwhm[o_i] - ref_fwhm[r_i]) / max(15.0, 0.5 * ref_fwhm[r_i])) ** 2))
                    + 0.10 * float(max(0.0, 1.0 - 0.5 * abs(obs_asym[o_i] - ref_asym[r_i])))
                )
                for r_i, o_i in matched_pairs
            ],
        )
    ]
    return float(score), n_matched, sorted(matched_wvls), depth_ratio_sim, diag_wvls, pair_details


def _apply_group_discrimination(s_obs, best_by_mineral):
    """Apply Stage 2 literature-based tie-breaking for overlapping mineral groups.

    Refines candidate scores when minerals share primary absorption positions
    (Al-OH phyllosilicates, carbonates, and Fe3+ oxides/sulfates), using
    secondary diagnostic features, band ratios, FWHM, and sub-band positions.

    References:
        Clark, R. N., King, T. V. V., Klejwa, M., Swayze, G. A., & Vergo, N.
        (1990). High spectral resolution reflectance spectroscopy of minerals.
        *JGR*, 95(B8), 12653-12680.

        Doublier, M. P., Roache, T., & Potel, S. (2010). Short-wavelength
        infrared spectroscopy: A new tool to determine illite crystallinity.
        *European Journal of Mineralogy*, 22(4), 605-618.

        Duke, E. F. (1994). Near infrared spectra of muscovite, Tschermak
        substitution, and metamorphic reaction progress. *Geology*, 22(7), 621-624.

        Gaffey, S. J. (1986). Spectral reflectance of carbonate minerals in the
        visible and near infrared (0.35-2.55 microns). *Am. Mineral.*, 71, 151-162.

        Post, J. L., & Noble, P. N. (1993). The near-infrared combination band
        frequencies of dioctahedral smectites, micas, and illites. *Clays and
        Clay Minerals*, 41(6), 639-644.

        Sherman, D. M., & Waite, T. D. (1985). Electronic spectra of Fe3+ oxides
        and oxide hydroxides in the near IR to near UV. *Am. Mineral.*, 70, 1262-1269.

        Swayze, G. A., et al. (2000). Using imaging spectroscopy to map acidic
        mine waste. *Environ. Sci. Technol.*, 34(1), 47-54.
    """
    if not best_by_mineral:
        return

    w = s_obs["wavelength"].to_numpy(dtype=float)
    d = s_obs["depth"].to_numpy(dtype=float)
    fwhm = s_obs["fwhm"].to_numpy(dtype=float)

    def _adjust(mineral_name, delta):
        for key, rec in best_by_mineral.items():
            if key.lower() == mineral_name.lower():
                rec["score"] = round(float(np.clip(rec["score"] + delta, 0.0, 1.0)), 4)

    # 1. Al-OH Phyllosilicates (Kaolinite, Dickite, Illite, Muscovite, Montmorillonite)
    aloh_group = {"kaolinite", "dickite", "illite", "muscovite", "montmorillonite"}
    if any(k.lower() in aloh_group for k in best_by_mineral):
        has_2200 = np.any((w >= 2190.0) & (w <= 2225.0))
        has_2165 = np.any((w >= 2155.0) & (w <= 2185.0))
        has_sec_aloh = np.any((w >= 2340.0) & (w <= 2365.0)) or np.any((w >= 2430.0) & (w <= 2450.0))

        if has_2200 and has_2165:
            # Clark et al. (1990): 2165 nm doublet/shoulder diagnostic of kaolin group
            _adjust("Kaolinite", 0.08)
            _adjust("Dickite", 0.08)
            _adjust("Muscovite", -0.04)
            _adjust("Illite", -0.04)
            _adjust("Montmorillonite", -0.04)

        if has_sec_aloh:
            # Clark et al. (1990), Post & Noble (1993): 2348/2435 nm in micas/illite, absent in smectite
            _adjust("Muscovite", 0.05)
            _adjust("Illite", 0.05)
            _adjust("Montmorillonite", -0.06)

        # Hydration ratio D_1900 / D_2200 (only if no hydrated sulfate owns 1940 nm)
        hydrated_sulfates = {"gypsum", "mirabilite", "bloedite", "epsomite", "copiapite"}
        has_hydrated_sulfate = any(
            k.lower() in hydrated_sulfates and rec["score"] >= 0.5
            for k, rec in best_by_mineral.items()
        )
        m_1900 = (w >= 1890.0) & (w <= 1960.0)
        m_2200 = (w >= 2190.0) & (w <= 2225.0)
        if not has_2165 and not has_hydrated_sulfate and np.any(m_2200):
            d_2200 = float(np.max(d[m_2200]))
            d_1900 = float(np.max(d[m_1900])) if np.any(m_1900) else 0.0
            ratio_19_22 = d_1900 / max(d_2200, 1e-6)
            # Post & Noble (1993), Doublier et al. (2010)
            if ratio_19_22 > 1.1:
                _adjust("Montmorillonite", 0.06)
                _adjust("Muscovite", -0.06)
            elif ratio_19_22 < 0.35:
                _adjust("Muscovite", 0.06)
                _adjust("Montmorillonite", -0.06)
            else:
                _adjust("Illite", 0.05)

            # Duke (1994), Doublier et al. (2010): sharp 2200 nm FWHM in muscovite
            fwhm_2200 = float(fwhm[m_2200][np.argmax(d[m_2200])])
            if fwhm_2200 < 45.0:
                _adjust("Muscovite", 0.04)
            else:
                _adjust("Illite", 0.03)
                _adjust("Montmorillonite", 0.02)

    # 2. Carbonates (Aragonite, Dolomite, Calcite) - Gaffey (1986)
    carb_group = {"aragonite", "dolomite", "calcite"}
    if any(k.lower() in carb_group for k in best_by_mineral):
        m_co3 = (w >= 2305.0) & (w <= 2352.0)
        if np.any(m_co3):
            w_co3 = float(w[m_co3][np.argmax(d[m_co3])])
            if w_co3 < 2318.0:
                _adjust("Aragonite", 0.06)
                _adjust("Calcite", -0.06)
            elif w_co3 < 2328.0:
                _adjust("Dolomite", 0.06)
                _adjust("Calcite", -0.05)
            elif w_co3 >= 2332.0:
                _adjust("Calcite", 0.06)
                _adjust("Aragonite", -0.06)
                _adjust("Dolomite", -0.06)

    # 3. Fe3+ Oxides & Sulfates (Hematite, Goethite, Jarosite) - Sherman & Waite (1985), Swayze et al. (2000)
    # Intentionally avoids relying on noisy ~400 nm UV/blue charge-transfer edge.
    fe_group = {"hematite", "goethite", "jarosite"}
    if any(k.lower() in fe_group for k in best_by_mineral):
        m_fe = (w >= 850.0) & (w <= 960.0)
        has_2265 = np.any((w >= 2255.0) & (w <= 2275.0))
        if np.any(m_fe):
            w_fe = float(w[m_fe][np.argmax(d[m_fe])])
            if has_2265 and w_fe >= 905.0:
                _adjust("Jarosite", 0.08)
            elif w_fe < 890.0:
                _adjust("Hematite", 0.06)
                _adjust("Goethite", -0.04)
            elif w_fe <= 935.0 and not has_2265:
                _adjust("Goethite", 0.06)
                _adjust("Hematite", -0.04)


def identify_minerals(
    features_df,
    library=None,
    continuum_removed=True,
    mode="mixture",
    top_n=5,
    sigma_vnir=20.0,
    sigma_swir=8.0,
    min_score=0.25,
    min_residual_score=0.12,
    min_feature_depth=0.005,
    min_ref_coverage=0.5,
    require_top_diagnostic=True,
    wavelength_range=(380.0, 2480.0),
    suppress_subsets=True,
    discriminate_groups=True,
    environment=None,
    include_minerals=None,
    exclude_minerals=None,
    bad_bands=None,
    downweight_anhydrous_water=True,
    flag_vswir_transparent=True,
    generalize_minerals=False,
):
    """Identify candidate minerals by matching absorption features to USGS splib07a.

    Uses Inverse Mineral Frequency (IDF) specificity weighting so common
    H2O/OH bands (~1400 nm, ~1920 nm) do not overshadow diagnostic mineral
    absorptions, together with a region-aware Gaussian distance kernel that
    accounts for broader crystal-field shifts in the VNIR (<1100 nm) and
    narrower vibrational shifts in the SWIR (>=1100 nm).

    References:
        Clark, R. N., et al. (2003). Imaging spectroscopy: Earth and planetary
        remote sensing with the USGS Tetracorder and expert systems. *JGR*, 108.

        van der Meer, F. (2004). Analysis of spectral absorption features in
        hyperspectral imagery. *Int. J. Appl. Earth Obs. Geoinf.*, 5(1), 55-68.

    Args:
        features_df: Tidy features DataFrame from :func:`RSAbs.features.extract_features`.
        library: Optional custom mineral lookup table. If None, loads the
            embedded USGS lookup table matching ``continuum_removed``.
        continuum_removed: Must match the continuum-removal state of the input
            spectra so like-to-like LUT comparison is enforced.
        mode: Matching mode:
            ``'mixture'`` (default) evaluates IDF-weighted reference recall with
            region-aware Gaussian wavelength distance, without penalizing extra
            bands from co-occurring minerals or grain-size shape differences.
            ``'pure'`` additionally incorporates observed-band precision,
            FWHM/asymmetry similarity, and relative depth-ratio consistency.
        top_n: Maximum number of top-scoring mineral candidates per sample.
        sigma_vnir: Gaussian distance scale (nm) for VNIR bands (<1100 nm).
        sigma_swir: Gaussian distance scale (nm) for SWIR bands (>=1100 nm).
        min_score: Minimum full-spectrum match score (0-1) required to report.
        min_residual_score: Minimum unexplained residual score (0-1) required
            for secondary mineral candidates when ``suppress_subsets=True``.
        min_feature_depth: Minimum observed feature depth considered.
        min_ref_coverage: Minimum fraction (0-1) of a reference mineral's
            features that must be matched (suite-completeness check).
        require_top_diagnostic: If True, requires the mineral's #1 diagnostic
            band (and >=2 of top 3 for >=3-band minerals) to be present.
        wavelength_range: Optional ``(min_nm, max_nm)`` window for matching.
        suppress_subsets: If True (default), uses iterative residual scoring
            to suppress secondary candidates riding on already-explained bands.
        discriminate_groups: If True (default), applies Stage 2 literature-based
            tie-breaking for overlapping mineral groups (Al-OH clays/micas,
            carbonates, and Fe3+ oxides/sulfates).
        environment: Optional geological environment preset (``'all'``,
            ``'evaporite_playa'``, ``'lacustrine_carbonate'``,
            ``'clastic_redbed'``, ``'hydrothermal_alteration'``, or
            ``'marine_carbonate'``). See :func:`list_environments` for exact
            mineral lists.
        include_minerals: Optional whitelist of mineral names to restrict to.
        exclude_minerals: Optional blacklist of mineral names to exclude.
        bad_bands: Optional atmospheric water-vapor intervals (``'default'`` or
            sequence of ``(lo, hi)`` nm tuples) to exclude from reference
            diagnostic ranking and coverage checks. Defaults to ``None``.
        downweight_anhydrous_water: If True (default), down-weights ~1400/1900 nm
            adsorbed H2O bands on non-Fe-silicate anhydrous minerals so they are
            not promoted to #1 diagnostic features.
        flag_vswir_transparent: If True (default), adds a boolean
            ``vswir_transparent`` column flagging minerals lacking diagnostic
            VSWIR absorptions (Hunt, 1977; Clark et al., 1990, 2003).
        generalize_minerals: If True, collapses compositional/REE/Fe-Mg
            sub-species labels (e.g. ``Alunite0.35K + .65Na``) into parent
            mineral names via :data:`PARENT_MINERAL_MAP`.

    Returns:
        pd.DataFrame: Ranked mineral candidates per sample with columns:
        ``['sample', 'mineral', 'score', 'residual_score', 'depth_ratio_sim',
        'n_matched', 'n_ref_features', 'n_obs_features', 'matched_wavelengths',
        'diagnostic_wavelengths', 'ref_spectrum_id']``.
    """
    if mode not in {"mixture", "pure"}:
        raise ValueError("mode must be 'mixture' or 'pure'.")

    cols = [
        "sample",
        "mineral",
        "score",
        "residual_score",
        "depth_ratio_sim",
        "n_matched",
        "n_ref_features",
        "n_obs_features",
        "matched_wavelengths",
        "diagnostic_wavelengths",
        "ref_spectrum_id",
    ]
    if flag_vswir_transparent:
        cols.append("vswir_transparent")
    if features_df is None or features_df.empty:
        return pd.DataFrame(columns=cols)

    is_default = library is None
    lib = load_usgs_library(continuum_removed=continuum_removed) if is_default else library.copy()
    if lib.empty:
        return pd.DataFrame(columns=cols)

    if generalize_minerals:
        lib["mineral"] = lib["mineral"].map(
            lambda m: PARENT_MINERAL_MAP.get(str(m).lower(), str(m))
        )

    obs = features_df[features_df["depth"] >= min_feature_depth].copy()
    if wavelength_range is not None:
        lo, hi = wavelength_range
        obs = obs[(obs["wavelength"] >= lo) & (obs["wavelength"] <= hi)]
        lib = lib[(lib["wavelength"] >= lo) & (lib["wavelength"] <= hi)]

    if obs.empty or lib.empty:
        return pd.DataFrame(columns=cols)

    resolved_bad = _resolve_bad_bands(bad_bands)
    lib = _apply_reference_priors(
        lib,
        bad_bands=resolved_bad,
        downweight_anhydrous_water=downweight_anhydrous_water,
    )
    if lib.empty:
        return pd.DataFrame(columns=cols)

    # Compute IDF on the full library before domain filtering so diagnostic
    # specificity weights remain globally calibrated across all 224 minerals.
    cache_key = (
        ("default", bool(continuum_removed), wavelength_range, resolved_bad, bool(generalize_minerals))
        if is_default
        else None
    )
    if cache_key is not None and cache_key in _IDF_CACHE:
        idf_map, bin_width_nm = _IDF_CACHE[cache_key]
    else:
        idf_map, bin_width_nm = _compute_idf_weights(lib)
        if cache_key is not None:
            _IDF_CACHE[cache_key] = (idf_map, bin_width_nm)

    # Apply geological domain constraints (environment preset, whitelist, blacklist)
    allowed = None
    if environment is not None and str(environment).lower() != "all":
        env_key = str(environment).lower()
        if env_key not in ENVIRONMENT_PRESETS:
            raise ValueError(
                f"Unknown environment '{environment}'. Available: {list(ENVIRONMENT_PRESETS.keys())} or 'all'."
            )
        allowed = {m.lower() for m in ENVIRONMENT_PRESETS[env_key]}
    if include_minerals is not None:
        inc = {str(m).lower() for m in include_minerals}
        allowed = inc if allowed is None else (allowed & inc)
    if allowed is not None:
        lib = lib[lib["mineral"].str.lower().isin(allowed)]
    if exclude_minerals is not None:
        exc = {str(m).lower() for m in exclude_minerals}
        lib = lib[~lib["mineral"].str.lower().isin(exc)]

    if lib.empty:
        return pd.DataFrame(columns=cols)

    ref_groups = [
        (spec_id, str(grp["mineral"].iloc[0]), grp)
        for spec_id, grp in lib.groupby("spectrum_id", sort=False)
    ]

    results = []
    for sample, s_obs in obs.groupby("sample", sort=False):
        best_by_mineral = {}
        n_obs = len(s_obs)
        for spec_id, mineral, grp in ref_groups:
            score, n_matched, matched_wvls, ratio_sim, diag_wvls, pair_details = _score_spectrum_against_reference(
                s_obs,
                grp,
                mode=mode,
                sigma_vnir=sigma_vnir,
                sigma_swir=sigma_swir,
                idf_map=idf_map,
                bin_width_nm=bin_width_nm,
                min_ref_coverage=min_ref_coverage,
                require_top_diagnostic=require_top_diagnostic,
            )
            if score < min_score or n_matched == 0:
                continue
            prev = best_by_mineral.get(mineral)
            if prev is None or score > prev["score"]:
                best_by_mineral[mineral] = {
                    "sample": sample,
                    "mineral": mineral,
                    "score": round(score, 4),
                    "residual_score": round(score, 4),
                    "depth_ratio_sim": round(ratio_sim, 4),
                    "n_matched": int(n_matched),
                    "n_ref_features": int(len(grp)),
                    "n_obs_features": int(n_obs),
                    "matched_wavelengths": ", ".join(str(w) for w in matched_wvls),
                    "diagnostic_wavelengths": ", ".join(str(w) for w in diag_wvls),
                    "ref_spectrum_id": spec_id,
                    **(
                        {"vswir_transparent": mineral.lower() in VSWIR_TRANSPARENT_MINERALS}
                        if flag_vswir_transparent
                        else {}
                    ),
                    "_pair_details": pair_details,
                }

        if discriminate_groups:
            _apply_group_discrimination(s_obs, best_by_mineral)

        remaining = sorted(best_by_mineral.values(), key=lambda r: -r["score"])
        if suppress_subsets:
            selected = []
            explained_obs = set()
            while remaining and len(selected) < top_n:
                if not selected:
                    pick = remaining.pop(0)
                    pick["residual_score"] = pick["score"]
                    explained_obs.update(o_i for o_i, _, _ in pick["_pair_details"])
                    selected.append(pick)
                else:
                    # Re-score remaining candidates solely on unexplained observed bands
                    scored_rem = []
                    for cand in remaining:
                        unexp = [
                            (o_i, rw_q, ow_q)
                            for o_i, rw_q, ow_q in cand["_pair_details"]
                            if o_i not in explained_obs
                        ]
                        if not unexp:
                            continue
                        res_ref = sum(rw_q for _, rw_q, _ in unexp)
                        res_obs = sum(ow_q for _, _, ow_q in unexp)
                        res_score = 0.65 * res_ref + 0.35 * res_obs
                        if res_score >= min_residual_score:
                            cand["residual_score"] = round(res_score, 4)
                            scored_rem.append(cand)
                    if not scored_rem:
                        break
                    scored_rem.sort(key=lambda r: -r["residual_score"])
                    pick = scored_rem.pop(0)
                    explained_obs.update(o_i for o_i, _, _ in pick["_pair_details"])
                    selected.append(pick)
                    remaining = scored_rem
            for r in selected:
                r.pop("_pair_details", None)
            results.extend(selected)
        else:
            for r in remaining[:top_n]:
                r.pop("_pair_details", None)
            results.extend(remaining[:top_n])

    return pd.DataFrame(results, columns=cols)
