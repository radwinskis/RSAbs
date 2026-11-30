"""Absorption feature detection and geometric parameterization.

Implements sub-band wavelength minimum refinement (Rodger et al., 2012),
continuum-removed and local-continuum band depth (Clark & Roush, 1984),
and geometric absorption parameters including FWHM, asymmetry, shoulder
positions, and integrated band area (van der Meer, 2004).
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def _parabolic_minimum(x, y, idx):
    """Refine discrete local minimum using 3-point quadratic interpolation.

    References
    ----------
    Rodger, A., Laukamp, C., Haest, M., & Cudahy, T. (2012). A simple
    quadratic method of absorption feature wavelength estimation in continuum
    removed spectra. *Remote Sensing of Environment*, 118, 273-283.
    """
    if idx <= 0 or idx >= len(x) - 1:
        return float(x[idx]), float(y[idx])

    xs = x[idx - 1 : idx + 2]
    ys = y[idx - 1 : idx + 2]
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        return float(x[idx]), float(y[idx])

    # Shift x around x[idx] for numerical stability
    dx = xs - xs[1]
    coeffs = np.polyfit(dx, ys, 2)
    a, b, c = coeffs
    if a <= 1e-12:
        return float(x[idx]), float(y[idx])

    x_vertex_rel = -b / (2.0 * a)
    if x_vertex_rel < dx[0] or x_vertex_rel > dx[2]:
        return float(x[idx]), float(y[idx])

    x_min = float(xs[1] + x_vertex_rel)
    y_min = float(a * x_vertex_rel ** 2 + b * x_vertex_rel + c)
    return x_min, y_min


def _half_max_crossings(x_seg, depth_seg, min_pos_in_seg, half_depth):
    """Find left and right wavelengths where absorption depth crosses half_depth."""
    # Left side: walk outward from minimum toward left shoulder
    x_left = float(x_seg[0])
    for j in range(min_pos_in_seg, 0, -1):
        d1 = depth_seg[j]
        d0 = depth_seg[j - 1]
        if d1 >= half_depth >= d0:
            denom = d1 - d0
            frac = (half_depth - d0) / denom if abs(denom) > 1e-12 else 0.5
            x_left = float(x_seg[j - 1] + frac * (x_seg[j] - x_seg[j - 1]))
            break

    # Right side: walk outward from minimum toward right shoulder
    x_right = float(x_seg[-1])
    for j in range(min_pos_in_seg, len(depth_seg) - 1):
        d0 = depth_seg[j]
        d1 = depth_seg[j + 1]
        if d0 >= half_depth >= d1:
            denom = d0 - d1
            frac = (d0 - half_depth) / denom if abs(denom) > 1e-12 else 0.5
            x_right = float(x_seg[j] + frac * (x_seg[j + 1] - x_seg[j]))
            break

    return x_left, x_right


def extract_spectrum_features(
    wavelengths,
    reflectance,
    continuum_removed=True,
    min_depth=0.005,
    min_prominence=0.002,
    min_distance_nm=10.0,
    min_width_nm=4.0,
    refine_wavelength=True,
):
    """Detect and parameterize all absorption features in a single spectrum.

    Refines discrete minima via 3-point quadratic interpolation (Rodger et al.,
    2012), computes continuum-removed or local-continuum band depth (Clark &
    Roush, 1984), and extracts FWHM, integrated band area, shoulder positions,
    and normalized area asymmetry ``(A_right - A_left) / (A_right + A_left)``
    (van der Meer, 2004).

    References:
        Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy:
        Quantitative analysis techniques for remote sensing applications.
        *JGR*, 89(B7), 6329-6340.

        Rodger, A., Laukamp, C., Haest, M., & Cudahy, T. (2012). A simple
        quadratic method of absorption feature wavelength estimation in
        continuum removed spectra. *Remote Sensing of Environment*, 118, 273-283.

        van der Meer, F. (2004). Analysis of spectral absorption features in
        hyperspectral imagery. *Int. J. Appl. Earth Obs. Geoinf.*, 5(1), 55-68.

    Args:
        wavelengths: 1D array-like of wavelengths (nm).
        reflectance: 1D array-like of reflectance (or continuum-removed) values.
        continuum_removed: If True, depth is ``1.0 - R_min``. If False, a local
            linear continuum is constructed between each feature's shoulders.
        min_depth: Minimum absorption depth (0-1) required to retain a feature.
        min_prominence: Minimum peak prominence passed to ``scipy.signal.find_peaks``.
        min_distance_nm: Minimum separation between adjacent minima in nm.
        min_width_nm: Minimum peak width in nm.
        refine_wavelength: If True, apply 3-point parabolic interpolation.

    Returns:
        pd.DataFrame: Tidy DataFrame with columns ``['wavelength', 'depth',
        'prominence', 'fwhm', 'asymmetry', 'area', 'left_shoulder',
        'right_shoulder', 'width_full']``.
    """
    wvl = np.asarray(wavelengths, dtype=float).flatten()
    y = np.asarray(reflectance, dtype=float).flatten()

    valid = np.isfinite(wvl) & np.isfinite(y)
    if np.sum(valid) < 5:
        return pd.DataFrame(
            columns=[
                "wavelength",
                "depth",
                "prominence",
                "fwhm",
                "asymmetry",
                "area",
                "left_shoulder",
                "right_shoulder",
                "width_full",
            ]
        )

    wv = wvl[valid]
    yv = y[valid]
    order = np.argsort(wv)
    wv = wv[order]
    yv = yv[order]

    # Convert physical nm constraints to sample counts
    d_wvl = float(np.median(np.diff(wv)))
    d_wvl = max(d_wvl, 1e-6)
    distance_pts = max(1, int(round(min_distance_nm / d_wvl)))
    width_pts = max(1, min_width_nm / d_wvl)

    peaks, props = find_peaks(
        -yv,
        prominence=min_prominence,
        distance=distance_pts,
        width=width_pts,
    )

    records = []
    for k, idx in enumerate(peaks):
        lb = int(props["left_bases"][k])
        rb = int(props["right_bases"][k])
        prom = float(props["prominences"][k])

        if refine_wavelength:
            w_min, y_min = _parabolic_minimum(wv, yv, idx)
        else:
            w_min, y_min = float(wv[idx]), float(yv[idx])

        x_seg = wv[lb : rb + 1]
        y_seg = yv[lb : rb + 1]

        if continuum_removed:
            cont_seg = np.ones_like(y_seg)
            cont_at_min = 1.0
        else:
            cont_seg = np.interp(x_seg, [wv[lb], wv[rb]], [yv[lb], yv[rb]])
            cont_at_min = float(np.interp(w_min, [wv[lb], wv[rb]], [yv[lb], yv[rb]]))

        with np.errstate(divide="ignore", invalid="ignore"):
            rel_seg = np.where(cont_seg > 1e-12, y_seg / cont_seg, 1.0)
        depth_seg = np.clip(1.0 - rel_seg, 0.0, None)

        if cont_at_min > 1e-12:
            depth = max(0.0, 1.0 - (y_min / cont_at_min))
        else:
            depth = 0.0

        if depth < min_depth:
            continue

        min_pos_in_seg = idx - lb
        half_depth = 0.5 * depth
        x_half_l, x_half_r = _half_max_crossings(x_seg, depth_seg, min_pos_in_seg, half_depth)
        fwhm = max(0.0, x_half_r - x_half_l)

        # Integrated band area and asymmetry (van der Meer, 2004)
        total_area = float(np.trapezoid(depth_seg, x_seg))
        left_x = np.append(x_seg[: min_pos_in_seg + 1], w_min) if w_min > x_seg[min_pos_in_seg] else x_seg[: min_pos_in_seg + 1]
        left_d = np.append(depth_seg[: min_pos_in_seg + 1], depth) if w_min > x_seg[min_pos_in_seg] else depth_seg[: min_pos_in_seg + 1]
        right_x = np.insert(x_seg[min_pos_in_seg:], 0, w_min) if w_min < x_seg[min_pos_in_seg] else x_seg[min_pos_in_seg:]
        right_d = np.insert(depth_seg[min_pos_in_seg:], 0, depth) if w_min < x_seg[min_pos_in_seg] else depth_seg[min_pos_in_seg:]

        # Ensure monotonic x for trapezoid integration
        if len(left_x) >= 2 and np.all(np.diff(left_x) >= 0):
            area_left = float(np.trapezoid(left_d, left_x))
        else:
            area_left = float(np.trapezoid(depth_seg[: min_pos_in_seg + 1], x_seg[: min_pos_in_seg + 1]))

        if len(right_x) >= 2 and np.all(np.diff(right_x) >= 0):
            area_right = float(np.trapezoid(right_d, right_x))
        else:
            area_right = float(np.trapezoid(depth_seg[min_pos_in_seg:], x_seg[min_pos_in_seg:]))

        denom_area = area_left + area_right
        asymmetry = (area_right - area_left) / denom_area if denom_area > 1e-12 else 0.0

        records.append(
            {
                "wavelength": w_min,
                "depth": float(depth),
                "prominence": prom,
                "fwhm": float(fwhm),
                "asymmetry": float(asymmetry),
                "area": total_area,
                "left_shoulder": float(wv[lb]),
                "right_shoulder": float(wv[rb]),
                "width_full": float(wv[rb] - wv[lb]),
            }
        )

    return pd.DataFrame(records)


def extract_features(
    spectra_df,
    wavelengths,
    continuum_removed=True,
    min_depth=0.005,
    min_prominence=0.002,
    min_distance_nm=10.0,
    min_width_nm=4.0,
    refine_wavelength=True,
):
    """Extract absorption features across all spectra in a DataFrame.

    Args:
        spectra_df: Spectra DataFrame with samples as columns.
        wavelengths: 1D array-like of wavelengths (nm).
        continuum_removed: Whether ``spectra_df`` is already continuum-removed.
        min_depth: Minimum absorption depth (0-1).
        min_prominence: Minimum peak prominence.
        min_distance_nm: Minimum separation between adjacent minima (nm).
        min_width_nm: Minimum peak width (nm).
        refine_wavelength: Whether to apply 3-point parabolic refinement.

    Returns:
        pd.DataFrame: Long-format (tidy) DataFrame with a ``'sample'`` column
        and one row per detected absorption feature.
    """
    frames = []
    for col in spectra_df.columns:
        feat_df = extract_spectrum_features(
            wavelengths=wavelengths,
            reflectance=spectra_df[col].to_numpy(dtype=float),
            continuum_removed=continuum_removed,
            min_depth=min_depth,
            min_prominence=min_prominence,
            min_distance_nm=min_distance_nm,
            min_width_nm=min_width_nm,
            refine_wavelength=refine_wavelength,
        )
        if not feat_df.empty:
            feat_df.insert(0, "sample", col)
            frames.append(feat_df)

    if not frames:
        return pd.DataFrame(
            columns=[
                "sample",
                "wavelength",
                "depth",
                "prominence",
                "fwhm",
                "asymmetry",
                "area",
                "left_shoulder",
                "right_shoulder",
                "width_full",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def filter_features(
    features_df,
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
    """Filter a tidy absorption features DataFrame by wavelength, size, or sample.

    Args:
        features_df: Output DataFrame from :func:`extract_features`.
        min_wavelength: Minimum wavelength (nm), inclusive.
        max_wavelength: Maximum wavelength (nm), inclusive.
        wavelength_ranges: Optional list of ``(start_nm, end_nm)`` intervals;
            retains features falling within any interval.
        min_depth: Minimum absorption depth.
        max_depth: Maximum absorption depth.
        min_prominence: Minimum peak prominence.
        min_fwhm: Minimum FWHM (nm).
        max_fwhm: Maximum FWHM (nm).
        min_area: Minimum integrated band area.
        samples: Optional list of sample names to retain.

    Returns:
        pd.DataFrame: Filtered copy of ``features_df``.
    """
    if features_df.empty:
        return features_df.copy()

    mask = np.ones(len(features_df), dtype=bool)
    if samples is not None:
        mask &= features_df["sample"].isin(samples)
    if min_wavelength is not None:
        mask &= features_df["wavelength"] >= min_wavelength
    if max_wavelength is not None:
        mask &= features_df["wavelength"] <= max_wavelength
    if wavelength_ranges is not None:
        range_mask = np.zeros(len(features_df), dtype=bool)
        for lo, hi in wavelength_ranges:
            range_mask |= (features_df["wavelength"] >= lo) & (features_df["wavelength"] <= hi)
        mask &= range_mask
    if min_depth is not None:
        mask &= features_df["depth"] >= min_depth
    if max_depth is not None:
        mask &= features_df["depth"] <= max_depth
    if min_prominence is not None:
        mask &= features_df["prominence"] >= min_prominence
    if min_fwhm is not None:
        mask &= features_df["fwhm"] >= min_fwhm
    if max_fwhm is not None:
        mask &= features_df["fwhm"] <= max_fwhm
    if min_area is not None:
        mask &= features_df["area"] >= min_area

    return features_df.loc[mask].reset_index(drop=True)
