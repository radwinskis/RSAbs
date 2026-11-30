"""Backward-compatible functional wrappers for RSAbs v0.8.1 API."""

import numpy as np
import pandas as pd

from .features import extract_features, filter_features


def _legacy_params(integrity):
    if integrity == "ASD_CR":
        return dict(continuum_removed=True, min_distance_nm=25.0, min_width_nm=6.0, min_prominence=0.001, min_depth=0.001)
    if integrity == "ASD_Normal":
        return dict(continuum_removed=False, min_distance_nm=15.0, min_width_nm=5.0, min_prominence=0.001, min_depth=0.001)
    if integrity == "HyMap_CR":
        return dict(continuum_removed=True, min_distance_nm=5.0, min_width_nm=3.0, min_prominence=0.001, min_depth=0.001)
    raise ValueError(
        'Enter integrity argument based on available options: "ASD_CR", "ASD_Normal", or "HyMap_CR".'
    )


def _tidy_to_wide(tidy_df, columns, value_col):
    wide = {}
    for col in columns:
        vals = tidy_df.loc[tidy_df["sample"] == col, value_col].to_numpy()
        wide[col] = pd.Series(vals)
    return pd.DataFrame(wide)


def absorptions(spectra_df, wavelength_df, integrity="ASD_CR"):
    """Legacy wrapper returning a wide DataFrame of absorption wavelengths."""
    params = _legacy_params(integrity)
    wvl = wavelength_df.to_numpy(dtype=float).flatten()
    tidy = extract_features(spectra_df, wvl, refine_wavelength=False, **params)
    return _tidy_to_wide(tidy, spectra_df.columns, "wavelength")


def absorptions_depth(spectra_df, integrity="ASD_CR"):
    """Legacy wrapper returning a wide DataFrame of absorption depths."""
    params = _legacy_params(integrity)
    wvl = np.arange(len(spectra_df), dtype=float)
    tidy = extract_features(spectra_df, wvl, refine_wavelength=False, **params)
    return _tidy_to_wide(tidy, spectra_df.columns, "depth")


def seek_absorptions(
    absorptions_df,
    start_wavelength=350,
    end_wavelength=2500,
    wavelength_unit="nanometer",
):
    """Legacy wrapper filtering wide absorptions DataFrame by wavelength range."""
    if wavelength_unit not in {"nanometer", "micrometer"}:
        raise ValueError('wavelength_unit must be "nanometer" or "micrometer".')
    mask = (absorptions_df >= start_wavelength) & (absorptions_df <= end_wavelength)
    cols = absorptions_df.columns[mask.any(axis=0)]
    if len(cols) == 0:
        return pd.DataFrame()
    return absorptions_df[cols].where(mask[cols]).apply(lambda s: pd.Series(s.dropna().to_numpy()))


def seek_absorptions_depth(
    spectra_df,
    wavelength_df,
    integrity="ASD_CR",
    start_wavelength=350,
    end_wavelength=2500,
    wavelength_unit="nanometer",
):
    """Legacy wrapper returning absorption depths within a wavelength range."""
    if wavelength_unit not in {"nanometer", "micrometer"}:
        raise ValueError('wavelength_unit must be "nanometer" or "micrometer".')
    params = _legacy_params(integrity)
    wvl = wavelength_df.to_numpy(dtype=float).flatten()
    tidy = extract_features(spectra_df, wvl, refine_wavelength=False, **params)
    filtered = filter_features(tidy, min_wavelength=start_wavelength, max_wavelength=end_wavelength)
    cols = [c for c in spectra_df.columns if c in set(filtered["sample"])]
    if not cols:
        return pd.DataFrame()
    return _tidy_to_wide(filtered, cols, "depth")
