"""Preprocessing utilities for VSWIR reflectance spectroscopy.

Provides continuum removal (Clark & Roush, 1984), ASD FieldSpec detector
splice correction, Savitzky-Golay / moving-average / Gaussian smoothing,
bad-band masking, and Gaussian spectral response function (SRF) resampling
for multispectral and hyperspectral sensors.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter


# Standard sensor bandpasses: (center_wavelength_nm, fwhm_nm)
SENSOR_PRESETS = {
    "landsat8": {
        "band_names": ["Coastal", "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"],
        "wavelengths": np.array([443.0, 482.0, 561.0, 655.0, 865.0, 1609.0, 2201.0]),
        "fwhm": np.array([16.0, 60.0, 57.0, 37.0, 28.0, 85.0, 187.0]),
    },
    "landsat9": {
        "band_names": ["Coastal", "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"],
        "wavelengths": np.array([443.0, 482.0, 561.0, 654.0, 865.0, 1608.0, 2201.0]),
        "fwhm": np.array([16.0, 60.0, 57.0, 37.0, 28.0, 85.0, 187.0]),
    },
    "sentinel2": {
        "band_names": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
        "wavelengths": np.array([443.0, 492.0, 560.0, 665.0, 704.0, 740.0, 783.0, 833.0, 865.0, 1614.0, 2202.0]),
        "fwhm": np.array([21.0, 66.0, 36.0, 31.0, 15.0, 15.0, 20.0, 106.0, 21.0, 91.0, 175.0]),
    },
    "aster": {
        "band_names": ["B1", "B2", "B3N", "B4", "B5", "B6", "B7", "B8", "B9"],
        "wavelengths": np.array([556.0, 661.0, 807.0, 1656.0, 2167.0, 2209.0, 2262.0, 2336.0, 2400.0]),
        "fwhm": np.array([80.0, 60.0, 100.0, 100.0, 40.0, 40.0, 50.0, 70.0, 70.0]),
    },
    "asd_1nm": {
        "band_names": None,
        "wavelengths": np.arange(350.0, 2501.0, 1.0),
        "fwhm": np.full(2151, 3.0),
    },
}

# Standard atmospheric water-vapor & detector-edge noisy regions (nm)
DEFAULT_BAD_BANDS = [
    (1350.0, 1420.0),
    (1800.0, 1960.0),
    (2420.0, 2500.0),
]


def _upper_convex_hull(wavelengths, reflectance):
    """Compute upper convex hull vertices using Andrew's monotone chain.

    Parameters
    ----------
    wavelengths : np.ndarray
        1D sorted array of wavelengths.
    reflectance : np.ndarray
        1D array of reflectance values (finite).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (hull_wavelengths, hull_reflectance) forming the upper envelope.
    """
    n = len(wavelengths)
    if n <= 2:
        return wavelengths.copy(), reflectance.copy()

    # Build upper hull from left to right: pop when turn is non-right (cross >= 0)
    hull_idx = []
    for i in range(n):
        while len(hull_idx) >= 2:
            i1 = hull_idx[-2]
            i2 = hull_idx[-1]
            cross = (
                (wavelengths[i2] - wavelengths[i1]) * (reflectance[i] - reflectance[i1])
                - (reflectance[i2] - reflectance[i1]) * (wavelengths[i] - wavelengths[i1])
            )
            if cross >= 0.0:
                hull_idx.pop()
            else:
                break
        hull_idx.append(i)

    idx = np.asarray(hull_idx, dtype=int)
    return wavelengths[idx], reflectance[idx]


def continuum_removal(spectra_df, wavelengths, method="convex_hull", window=None):
    """Apply continuum removal to reflectance spectra.

    Implements upper convex hull continuum removal (Clark & Roush, 1984)
    or local linear-baseline continuum removal over a specified window.

    References:
        Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy:
        Quantitative analysis techniques for remote sensing applications.
        *Journal of Geophysical Research*, 89(B7), 6329-6340.

    Args:
        spectra_df: DataFrame of reflectance spectra with samples as columns and
            bands as rows.
        wavelengths: 1D array-like of wavelengths corresponding to the rows of
            ``spectra_df``.
        method: Continuum method: ``'convex_hull'`` divides each spectrum by its
            upper convex hull; ``'linear'`` divides by a straight line between
            the window endpoints.
        window: Optional ``(start_wavelength, end_wavelength)`` subset (nm) to
            restrict continuum removal.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(continuum_removed_df, continuum_df)``
        with the same sample column names.
    """
    wvl = np.asarray(wavelengths, dtype=float).flatten()
    if len(wvl) != len(spectra_df):
        raise ValueError(
            f"Length of wavelengths ({len(wvl)}) must match rows in spectra_df ({len(spectra_df)})."
        )

    if window is not None:
        mask = (wvl >= window[0]) & (wvl <= window[1])
        wvl_sub = wvl[mask]
        df_sub = spectra_df.iloc[mask]
    else:
        wvl_sub = wvl
        df_sub = spectra_df

    order = np.argsort(wvl_sub)
    wvl_sorted = wvl_sub[order]

    cr_cols = {}
    cont_cols = {}
    for col in df_sub.columns:
        y = df_sub[col].to_numpy(dtype=float)[order]
        valid = np.isfinite(y)
        cont = np.full_like(y, np.nan, dtype=float)
        cr = np.full_like(y, np.nan, dtype=float)

        if np.sum(valid) >= 2:
            wv = wvl_sorted[valid]
            yv = y[valid]
            if method == "convex_hull":
                hx, hy = _upper_convex_hull(wv, yv)
                cont_valid = np.interp(wv, hx, hy)
            elif method == "linear":
                cont_valid = np.interp(wv, [wv[0], wv[-1]], [yv[0], yv[-1]])
            else:
                raise ValueError("method must be 'convex_hull' or 'linear'.")

            with np.errstate(divide="ignore", invalid="ignore"):
                cr_valid = np.where(cont_valid > 0, yv / cont_valid, np.nan)
            cont[valid] = cont_valid
            cr[valid] = cr_valid

        # Restore original row order if wavelengths were unsorted
        inv_order = np.argsort(order)
        cr_cols[col] = cr[inv_order]
        cont_cols[col] = cont[inv_order]

    cr_df = pd.DataFrame(cr_cols, index=df_sub.index)
    cont_df = pd.DataFrame(cont_cols, index=df_sub.index)
    return cr_df, cont_df


def splice_correction(
    spectra_df,
    wavelengths,
    splice_wavelengths=(1000.0, 1800.0),
    method="offset",
    fit_bands=5,
):
    """Correct detector splice jumps in ASD FieldSpec spectra.

    ASD FieldSpec 3 spectroradiometers exhibit step discontinuities at the
    VNIR/SWIR1 (1000 nm) and SWIR1/SWIR2 (1800 nm) detector boundaries.
    Using SWIR1 (the middle, most thermally stable InGaAs detector) as the
    reference, this function estimates the jump at each splice from a local
    linear fit on the SWIR1 side and shifts the VNIR and SWIR2 segments.

    References:
        Hueni, A., Damm, A., Kneubuehler, M., Schlaepfer, D., & Schaepman, M. E.
        (2017). Field and airborne spectroscopy cross validation - Some
        considerations. *IEEE JSTARS*, 10(3), 1117-1135.

    Args:
        spectra_df: Reflectance spectra DataFrame with samples as columns.
        wavelengths: 1D array-like of wavelengths (nm).
        splice_wavelengths: Detector boundary wavelengths ``(s1, s2)`` in nm.
        method: ``'offset'`` applies a constant additive shift to VNIR and SWIR2;
            ``'linear'`` tapers the VNIR shift linearly from 0 at the shortest
            wavelength to the full offset at ``s1``.
        fit_bands: Number of bands adjacent to the splice on the SWIR1 side used
            to extrapolate the expected reflectance across the boundary.

    Returns:
        pd.DataFrame: Splice-corrected spectra DataFrame.
    """
    wvl = np.asarray(wavelengths, dtype=float).flatten()
    if len(wvl) != len(spectra_df):
        raise ValueError("Length of wavelengths must match rows in spectra_df.")

    s1, s2 = splice_wavelengths
    vnir_mask = wvl <= s1
    swir1_mask = (wvl > s1) & (wvl <= s2)
    swir2_mask = wvl > s2

    if not np.any(swir1_mask):
        raise ValueError("No bands found in SWIR1 reference region between splice wavelengths.")

    corrected = {}
    swir1_wvl = wvl[swir1_mask]

    for col in spectra_df.columns:
        y = spectra_df[col].to_numpy(dtype=float).copy()

        # Splice 1: VNIR -> SWIR1
        if np.any(vnir_mask):
            n_fit = min(fit_bands, np.sum(swir1_mask))
            ref_x = swir1_wvl[:n_fit]
            ref_y = y[swir1_mask][:n_fit]
            if np.all(np.isfinite(ref_y)) and n_fit >= 2:
                coeffs = np.polyfit(ref_x, ref_y, 1)
                expected_at_s1 = np.polyval(coeffs, s1)
            else:
                expected_at_s1 = y[swir1_mask][0]

            vnir_edge_idx = np.where(vnir_mask)[0][-1]
            delta1 = expected_at_s1 - y[vnir_edge_idx]
            if np.isfinite(delta1):
                if method == "offset":
                    y[vnir_mask] += delta1
                elif method == "linear":
                    w_vnir = wvl[vnir_mask]
                    span = max(w_vnir[-1] - w_vnir[0], 1e-9)
                    taper = (w_vnir - w_vnir[0]) / span
                    y[vnir_mask] += delta1 * taper
                else:
                    raise ValueError("method must be 'offset' or 'linear'.")

        # Splice 2: SWIR1 -> SWIR2
        if np.any(swir2_mask):
            n_fit = min(fit_bands, np.sum(swir1_mask))
            ref_x = swir1_wvl[-n_fit:]
            ref_y = y[swir1_mask][-n_fit:]
            if np.all(np.isfinite(ref_y)) and n_fit >= 2:
                coeffs = np.polyfit(ref_x, ref_y, 1)
                expected_at_s2 = np.polyval(coeffs, s2)
            else:
                expected_at_s2 = y[swir1_mask][-1]

            swir2_edge_idx = np.where(swir2_mask)[0][0]
            delta2 = expected_at_s2 - y[swir2_edge_idx]
            if np.isfinite(delta2):
                y[swir2_mask] += delta2

        corrected[col] = y

    return pd.DataFrame(corrected, index=spectra_df.index)


def smooth_spectra(spectra_df, method="savgol", window_length=11, polyorder=2, sigma=2.0):
    """Smooth reflectance spectra to suppress high-frequency sensor noise.

    References:
        Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of
        data by simplified least squares procedures. *Analytical Chemistry*,
        36(8), 1627-1639.

    Args:
        spectra_df: Spectra DataFrame with samples as columns.
        method: Smoothing filter (``'savgol'``, ``'moving_average'``, or ``'gaussian'``).
        window_length: Filter window size in bands (forced odd for ``'savgol'``).
        polyorder: Polynomial order for Savitzky-Golay filter.
        sigma: Standard deviation (in bands) for Gaussian smoothing.

    Returns:
        pd.DataFrame: Smoothed spectra DataFrame.
    """
    smoothed = {}
    for col in spectra_df.columns:
        y = spectra_df[col].to_numpy(dtype=float)
        if method == "savgol":
            wl = int(window_length)
            if wl % 2 == 0:
                wl += 1
            wl = min(wl, len(y) if len(y) % 2 == 1 else len(y) - 1)
            if wl <= polyorder:
                smoothed[col] = y.copy()
            else:
                smoothed[col] = savgol_filter(y, window_length=wl, polyorder=polyorder, mode="interp")
        elif method == "moving_average":
            wl = max(1, int(window_length))
            kernel = np.ones(wl, dtype=float) / wl
            smoothed[col] = np.convolve(y, kernel, mode="same")
        elif method == "gaussian":
            smoothed[col] = gaussian_filter1d(y, sigma=float(sigma), mode="nearest")
        else:
            raise ValueError("method must be 'savgol', 'moving_average', or 'gaussian'.")

    return pd.DataFrame(smoothed, index=spectra_df.index)


def mask_bands(spectra_df, wavelengths, bad_ranges=None, interpolate=False):
    """Mask or linearly interpolate across noisy/water-vapor spectral regions.

    Args:
        spectra_df: Spectra DataFrame with samples as columns.
        wavelengths: 1D array-like of wavelengths (nm).
        bad_ranges: Optional list of ``(start_nm, end_nm)`` intervals to mask.
            Defaults to ``DEFAULT_BAD_BANDS`` (1350-1420, 1800-1960, 2420-2500 nm).
        interpolate: If True, linearly interpolate across masked regions instead
            of setting values to ``NaN``.

    Returns:
        pd.DataFrame: Masked spectra DataFrame.
    """
    wvl = np.asarray(wavelengths, dtype=float).flatten()
    if len(wvl) != len(spectra_df):
        raise ValueError("Length of wavelengths must match rows in spectra_df.")

    ranges = DEFAULT_BAD_BANDS if bad_ranges is None else bad_ranges
    bad_mask = np.zeros(len(wvl), dtype=bool)
    for lo, hi in ranges:
        bad_mask |= (wvl >= lo) & (wvl <= hi)

    out = spectra_df.copy()
    if not interpolate:
        out.iloc[bad_mask, :] = np.nan
    else:
        good_mask = ~bad_mask
        for col in out.columns:
            y = out[col].to_numpy(dtype=float)
            valid = good_mask & np.isfinite(y)
            if np.sum(valid) >= 2:
                out[col] = np.interp(wvl, wvl[valid], y[valid])
    return out


def resample_spectra(
    spectra_df,
    wavelengths,
    target="landsat8",
    target_wavelengths=None,
    target_fwhm=None,
):
    """Resample spectra to a target sensor or custom wavelength/FWHM grid.

    Uses Gaussian spectral response functions (SRF) parameterized by each
    target band's center wavelength and Full Width at Half Maximum (FWHM).

    Args:
        spectra_df: Input spectra DataFrame with samples as columns.
        wavelengths: Input 1D wavelength array (nm).
        target: Built-in sensor preset (``'landsat8'``, ``'landsat9'``,
            ``'sentinel2'``, ``'aster'``, ``'asd_1nm'``). Ignored if
            ``target_wavelengths`` is provided.
        target_wavelengths: Optional custom target center wavelengths (nm).
        target_fwhm: Optional FWHM (nm) per target band or scalar. If None when
            using ``target_wavelengths``, estimated from median band spacing.

    Returns:
        tuple[pd.DataFrame, np.ndarray]: ``(resampled_df, target_wavelengths)``.
    """
    wvl_in = np.asarray(wavelengths, dtype=float).flatten()
    if len(wvl_in) != len(spectra_df):
        raise ValueError("Length of wavelengths must match rows in spectra_df.")

    if target_wavelengths is not None:
        wvl_out = np.asarray(target_wavelengths, dtype=float).flatten()
        if target_fwhm is None:
            diffs = np.diff(np.sort(wvl_out))
            default_fwhm = float(np.median(diffs)) if len(diffs) > 0 else 10.0
            fwhm_out = np.full(len(wvl_out), default_fwhm)
        elif np.ndim(target_fwhm) == 0:
            fwhm_out = np.full(len(wvl_out), float(target_fwhm))
        else:
            fwhm_out = np.asarray(target_fwhm, dtype=float).flatten()
        band_names = None
    else:
        key = str(target).lower()
        if key not in SENSOR_PRESETS:
            raise ValueError(
                f"Unknown target preset '{target}'. Available: {list(SENSOR_PRESETS.keys())}"
            )
        preset = SENSOR_PRESETS[key]
        wvl_out = preset["wavelengths"]
        fwhm_out = preset["fwhm"]
        band_names = preset["band_names"]

    # sigma = FWHM / (2 * sqrt(2 * ln(2)))
    sigmas = fwhm_out / 2.3548200450309493

    # Build weight matrix (n_out, n_in)
    diff = wvl_in[None, :] - wvl_out[:, None]
    weights = np.exp(-0.5 * (diff / sigmas[:, None]) ** 2)

    resampled = {}
    for col in spectra_df.columns:
        y = spectra_df[col].to_numpy(dtype=float)
        valid = np.isfinite(y)
        w_valid = weights[:, valid]
        y_valid = y[valid]
        w_sum = w_valid.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_out = np.where(w_sum > 1e-12, (w_valid @ y_valid) / w_sum, np.nan)
        resampled[col] = y_out

    index = band_names if band_names is not None else wvl_out
    return pd.DataFrame(resampled, index=index), wvl_out
