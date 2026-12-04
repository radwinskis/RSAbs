"""Class-based primary interface for RSAbs spectral analysis."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from .features import extract_features, filter_features
from .preprocessing import (
    continuum_removal,
    mask_bands,
    resample_spectra,
    smooth_spectra,
    splice_correction,
)


def _normalize_unit(unit):
    u = str(unit).strip().lower()
    if u in {"nm", "nanometer", "nanometers"}:
        return "nm"
    if u in {"um", "micrometer", "micrometers", "micron", "microns"}:
        return "um"
    raise ValueError(
        f"Unsupported wavelength_unit '{unit}'. Use 'nanometer' ('nm') or 'micrometer' ('um')."
    )


class SpectralAnalyzer:
    """Object-oriented workflow for VSWIR reflectance preprocessing, feature extraction, and mineral ID.

    Encapsulates spectral data alongside wavelength metadata (in nanometers) and
    continuum-removal state so preprocessing, absorption parameterization,
    visualization, and like-to-like USGS mineral matching stay consistent.

    References:
        Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy:
        Quantitative analysis techniques for remote sensing applications.
        *Journal of Geophysical Research*, 89(B7), 6329-6340.

    Args:
        spectra: Input spectral data as a ``pd.DataFrame``, 1D/2D ``np.ndarray``,
            or path to a CSV file. If a DataFrame contains a wavelength column
            (e.g., ``'Wavelength'``, ``'wavelength'``, ``'wvl'``) and
            ``wavelengths`` is None, it is extracted automatically.
        wavelengths: 1D array-like, DataFrame, or Series of wavelength values.
        wavelength_unit: Unit of input wavelengths (``'nanometer'``/``'nm'`` or
            ``'micrometer'``/``'um'``). Converted internally to nanometers.
        continuum_removed: Whether input spectra are already continuum-removed.
        orient: Whether individual spectra are stored as ``'columns'`` (default)
            or ``'rows'``.
        bad_value: Optional sentinel value (e.g., ``-1.23e34``) to replace with ``NaN``.
    """

    def __init__(
        self,
        spectra,
        wavelengths=None,
        wavelength_unit="nanometer",
        continuum_removed=False,
        orient="columns",
        bad_value=None,
    ):
        if isinstance(spectra, (str, Path)):
            df = pd.read_csv(spectra, low_memory=False)
        elif isinstance(spectra, pd.DataFrame):
            df = spectra.copy()
        elif isinstance(spectra, np.ndarray):
            arr = np.asarray(spectra, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            df = pd.DataFrame(arr, columns=[f"Spectrum_{i+1}" for i in range(arr.shape[1])])
        else:
            raise TypeError("spectra must be a DataFrame, ndarray, or file path.")

        if orient == "rows":
            df = df.T
        elif orient != "columns":
            raise ValueError("orient must be 'columns' or 'rows'.")

        # Auto-detect wavelength column if wavelengths not explicitly supplied
        if wavelengths is None:
            wvl_col = None
            for col in df.columns:
                if str(col).strip().lower() in {"wavelength", "wavelengths", "wvl", "lambda", "band"}:
                    wvl_col = col
                    break
            if wvl_col is not None:
                wvl = df[wvl_col].to_numpy(dtype=float)
                df = df.drop(columns=[wvl_col])
            else:
                try:
                    wvl = df.index.to_numpy(dtype=float)
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        "wavelengths not provided and could not be inferred from a column or numeric index."
                    ) from exc
        else:
            if isinstance(wavelengths, (pd.DataFrame, pd.Series)):
                wvl = wavelengths.to_numpy(dtype=float).flatten()
            else:
                wvl = np.asarray(wavelengths, dtype=float).flatten()

        if len(wvl) != len(df):
            raise ValueError(
                f"Length of wavelengths ({len(wvl)}) does not match number of bands ({len(df)})."
            )

        unit = _normalize_unit(wavelength_unit)
        if unit == "um":
            wvl = wvl * 1000.0

        # Ensure numeric float DataFrame and handle sentinel bad values
        df = df.apply(pd.to_numeric, errors="coerce")
        if bad_value is not None:
            df = df.where(~np.isclose(df.to_numpy(dtype=float), float(bad_value), rtol=1e-5), np.nan)

        # Sort ascending by wavelength
        order = np.argsort(wvl)
        self.wavelengths = wvl[order]
        self.spectra = df.iloc[order].reset_index(drop=True)
        self.continuum_removed = bool(continuum_removed)
        self.continuum = None
        self.features_ = None

        if not self.continuum_removed and not self.spectra.empty:
            col_max = self.spectra.max(axis=0, skipna=True)
            col_min = self.spectra.min(axis=0, skipna=True)
            if ((col_max >= 0.995) & (col_max <= 1.005)).mean() >= 0.5 and (col_min >= 0.0).all():
                warnings.warn(
                    "Input spectra appear to be continuum-removed (column maxima ~= 1.0), "
                    "but continuum_removed=False. Pass continuum_removed=True so "
                    "identify_minerals() uses the continuum-removed USGS lookup table.",
                    UserWarning,
                    stacklevel=2,
                )

    def _clone(self, spectra, wavelengths=None, continuum_removed=None, continuum=None):
        obj = SpectralAnalyzer.__new__(SpectralAnalyzer)
        obj.wavelengths = self.wavelengths.copy() if wavelengths is None else np.asarray(wavelengths, dtype=float)
        obj.spectra = spectra.copy()
        obj.continuum_removed = self.continuum_removed if continuum_removed is None else bool(continuum_removed)
        obj.continuum = continuum
        obj.features_ = None
        return obj

    @property
    def sample_names(self):
        """List of sample/spectrum column names."""
        return list(self.spectra.columns)

    @property
    def n_samples(self):
        """Number of spectra."""
        return self.spectra.shape[1]

    @property
    def n_bands(self):
        """Number of spectral bands."""
        return self.spectra.shape[0]

    def splice_correct(self, splice_wavelengths=(1000.0, 1800.0), method="offset", fit_bands=5):
        """Return a new SpectralAnalyzer with ASD detector splice jumps corrected."""
        corr = splice_correction(
            self.spectra,
            self.wavelengths,
            splice_wavelengths=splice_wavelengths,
            method=method,
            fit_bands=fit_bands,
        )
        return self._clone(corr)

    def smooth(self, method="savgol", window_length=11, polyorder=2, sigma=2.0):
        """Return a new SpectralAnalyzer with smoothed spectra."""
        sm = smooth_spectra(
            self.spectra,
            method=method,
            window_length=window_length,
            polyorder=polyorder,
            sigma=sigma,
        )
        return self._clone(sm)

    def mask_bands(self, bad_ranges=None, interpolate=False):
        """Return a new SpectralAnalyzer with bad/water-vapor bands masked or interpolated."""
        masked = mask_bands(
            self.spectra,
            self.wavelengths,
            bad_ranges=bad_ranges,
            interpolate=interpolate,
        )
        return self._clone(masked)

    def continuum_remove(self, method="convex_hull", window=None):
        """Return a new SpectralAnalyzer with continuum-removed spectra."""
        cr_df, cont_df = continuum_removal(
            self.spectra,
            self.wavelengths,
            method=method,
            window=window,
        )
        if window is not None:
            mask = (self.wavelengths >= window[0]) & (self.wavelengths <= window[1])
            wvl_out = self.wavelengths[mask]
        else:
            wvl_out = self.wavelengths
        return self._clone(cr_df, wavelengths=wvl_out, continuum_removed=True, continuum=cont_df)

    def resample(self, target="landsat8", target_wavelengths=None, target_fwhm=None):
        """Return a new SpectralAnalyzer resampled to a target sensor or wavelength grid."""
        res_df, wvl_out = resample_spectra(
            self.spectra,
            self.wavelengths,
            target=target,
            target_wavelengths=target_wavelengths,
            target_fwhm=target_fwhm,
        )
        return self._clone(res_df, wavelengths=wvl_out, continuum_removed=self.continuum_removed)

    def extract_features(
        self,
        min_depth=0.005,
        min_prominence=0.002,
        min_distance_nm=15.0,
        min_width_nm=4.0,
        refine_wavelength=True,
        force=False,
    ):
        """Detect and parameterize all absorption features across all samples."""
        if self.features_ is None or force:
            self.features_ = extract_features(
                self.spectra,
                self.wavelengths,
                continuum_removed=self.continuum_removed,
                min_depth=min_depth,
                min_prominence=min_prominence,
                min_distance_nm=min_distance_nm,
                min_width_nm=min_width_nm,
                refine_wavelength=refine_wavelength,
            )
        return self.features_.copy()

    def filter_features(
        self,
        min_wavelength=None,
        max_wavelength=None,
        wavelength_ranges=None,
        min_depth=None,
        max_depth=None,
        min_prominence=None,
        min_fwhm=None,
        max_fwhm=None,
        min_area=None,
        samples=None,
    ):
        """Filter extracted absorption features by wavelength, depth, FWHM, area, or sample."""
        feats = self.extract_features()
        return filter_features(
            feats,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
            wavelength_ranges=wavelength_ranges,
            min_depth=min_depth,
            max_depth=max_depth,
            min_prominence=min_prominence,
            min_fwhm=min_fwhm,
            max_fwhm=max_fwhm,
            min_area=min_area,
            samples=samples,
        )

    def summary(self):
        """Return a per-sample summary DataFrame of detected absorption features."""
        feats = self.extract_features()
        if feats.empty:
            return pd.DataFrame(
                columns=["sample", "n_features", "deepest_wavelength", "max_depth", "mean_fwhm"]
            )
        rows = []
        for sample in self.sample_names:
            sub = feats[feats["sample"] == sample]
            if sub.empty:
                rows.append(
                    {
                        "sample": sample,
                        "n_features": 0,
                        "deepest_wavelength": np.nan,
                        "max_depth": np.nan,
                        "mean_fwhm": np.nan,
                    }
                )
            else:
                idx_max = sub["depth"].idxmax()
                rows.append(
                    {
                        "sample": sample,
                        "n_features": int(len(sub)),
                        "deepest_wavelength": float(sub.loc[idx_max, "wavelength"]),
                        "max_depth": float(sub.loc[idx_max, "depth"]),
                        "mean_fwhm": float(sub["fwhm"].mean()),
                    }
                )
        return pd.DataFrame(rows)

    def identify_minerals(
        self,
        top_n=5,
        mode="mixture",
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
        library=None,
        bad_bands=None,
        downweight_anhydrous_water=True,
        flag_vswir_transparent=True,
        generalize_minerals=False,
    ):
        """Match detected absorption features against the USGS mineral lookup table.

        Automatically selects either the continuum-removed or non-continuum-removed
        embedded USGS ``splib07a`` lookup table to match ``self.continuum_removed``
        (like-to-like comparison).

        References:
            Clark, R. N., et al. (2003). Imaging spectroscopy: Earth and planetary
            remote sensing with the USGS Tetracorder and expert systems. *JGR*, 108.

            Kokaly, R. F., et al. (2017). *USGS Spectral Library Version 7*
            (Data Series 1035). U.S. Geological Survey.

        Args:
            top_n: Maximum number of top-scoring mineral candidates per sample.
            mode: Matching mode (``'mixture'`` for IDF-weighted reference recall
                with region-aware Gaussian distance; ``'pure'`` to also weight
                observed precision, FWHM/asymmetry, and depth-ratio consistency).
            sigma_vnir: Gaussian distance scale (nm) for VNIR bands (<1100 nm).
            sigma_swir: Gaussian distance scale (nm) for SWIR bands (>=1100 nm).
            min_score: Minimum composite match score (0-1) required to report.
            min_residual_score: Minimum unexplained residual score (0-1) for
                secondary minerals when ``suppress_subsets=True``.
            min_feature_depth: Minimum depth of observed features considered.
            min_ref_coverage: Minimum fraction (0-1) of reference features
                that must be matched (suite-completeness check).
            require_top_diagnostic: If True, requires the #1 diagnostic band
                (and >=2 of top 3 for >=3-band minerals) to be present.
            wavelength_range: Optional ``(min_nm, max_nm)`` window for matching.
            suppress_subsets: If True, uses iterative residual scoring to
                suppress secondary candidates riding on already-explained bands.
            environment: Optional Utah geological environment preset
                (``'all'``, ``'evaporite_playa'``, ``'lacustrine_carbonate'``,
                ``'clastic_redbed'``, ``'hydrothermal_alteration'``, or
                ``'marine_carbonate'``). See ``RSAbs.list_environments()``.
            include_minerals: Optional whitelist of mineral names.
            exclude_minerals: Optional blacklist of mineral names.
            library: Optional custom mineral feature lookup table. If None,
                uses the embedded USGS ``splib07a`` Minerals lookup table.
            bad_bands: Optional atmospheric water-vapor intervals (``'default'`` or
                sequence of ``(lo, hi)`` nm tuples) to exclude from reference
                diagnostic ranking and coverage checks. Defaults to ``None``.
            downweight_anhydrous_water: If True (default), down-weights
                ~1400/1900 nm adsorbed H2O bands on anhydrous minerals.
            flag_vswir_transparent: If True (default), adds a boolean
                ``vswir_transparent`` column flagging VSWIR-featureless minerals.
            generalize_minerals: If True, collapses compositional/REE/Fe-Mg
                sub-species labels into parent mineral names.

        Returns:
            pd.DataFrame: Ranked mineral identification results per sample.
        """
        from .library import identify_minerals

        feats = self.extract_features()
        return identify_minerals(
            feats,
            library=library,
            continuum_removed=self.continuum_removed,
            mode=mode,
            top_n=top_n,
            sigma_vnir=sigma_vnir,
            sigma_swir=sigma_swir,
            min_score=min_score,
            min_residual_score=min_residual_score,
            min_feature_depth=min_feature_depth,
            min_ref_coverage=min_ref_coverage,
            require_top_diagnostic=require_top_diagnostic,
            wavelength_range=wavelength_range,
            suppress_subsets=suppress_subsets,
            discriminate_groups=discriminate_groups,
            environment=environment,
            include_minerals=include_minerals,
            exclude_minerals=exclude_minerals,
            bad_bands=bad_bands,
            downweight_anhydrous_water=downweight_anhydrous_water,
            flag_vswir_transparent=flag_vswir_transparent,
            generalize_minerals=generalize_minerals,
        )

    def plot(
        self,
        samples=None,
        annotation_mode="none",
        top_n_minerals=1,
        xlim=None,
        ylim=None,
        x_major_tick=200.0,
        x_minor_tick=50.0,
        y_major_tick=0.2,
        y_minor_tick=0.05,
        grid=True,
        stack_offset=0.0,
        reference_lines=None,
        title=None,
        figsize=(11, 5.5),
        ax=None,
        save_path=None,
        dpi=300,
        show_legend=True,
    ):
        """Plot spectra with optional feature minima or grouped mineral lines.

        Parameters
        ----------
        annotation_mode : {'none', 'features', 'minerals'}, default 'none'
            ``'features'`` draws vertical lines at detected absorption minima.
            ``'minerals'`` draws one deduplicated line per mineral diagnostic
            feature across all plotted samples.
        """
        from .visualization import plot_spectra

        feats = None
        mins = None
        mode = str(annotation_mode).lower()
        if mode in {"features", "minerals"}:
            feats = self.extract_features()
        if mode == "minerals":
            mins = self.identify_minerals(top_n=top_n_minerals)

        return plot_spectra(
            self.spectra,
            self.wavelengths,
            samples=samples,
            features_df=feats,
            minerals_df=mins,
            annotation_mode=mode,
            continuum_removed=self.continuum_removed,
            xlim=xlim,
            ylim=ylim,
            x_major_tick=x_major_tick,
            x_minor_tick=x_minor_tick,
            y_major_tick=y_major_tick,
            y_minor_tick=y_minor_tick,
            grid=grid,
            stack_offset=stack_offset,
            reference_lines=reference_lines,
            title=title,
            figsize=figsize,
            ax=ax,
            save_path=save_path,
            dpi=dpi,
            show_legend=show_legend,
        )

    def launch_viewer(self):
        """Launch the interactive desktop viewer window for this dataset."""
        from .viewer import launch_viewer

        launch_viewer(self)


# Convenient alias
RSAbs = SpectralAnalyzer
