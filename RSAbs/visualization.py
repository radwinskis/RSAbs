"""Visualization utilities for RSAbs (Jupyter-friendly & publication-ready).

Follows standard Matplotlib best practices with ``plt.subplots()``,
explicit X/Y axis labels, ``matplotlib.ticker.MultipleLocator`` major/minor
ticks, ``tight_layout()``, and optional 300 DPI ``.jpg`` + ``.svg`` export.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


PREFERRED_COLORS = [
    "darkslategrey",
    "darkcyan",
    "coral",
    "salmon",
    "cadetblue",
    "peru",
    "forestgreen",
]


def _get_palette(n):
    if n <= len(PREFERRED_COLORS):
        return PREFERRED_COLORS[:n]
    cmap = plt.get_cmap("tab20")
    extra = [cmap(i / max(1, n - len(PREFERRED_COLORS))) for i in range(n - len(PREFERRED_COLORS))]
    return PREFERRED_COLORS + extra


def _mineral_marker_lines(minerals_df, features_df, x_lim, tol_nm=15.0):
    """Collapse per-sample mineral matches into deduplicated mineral-feature lines.

    Groups matched wavelengths across all plotted samples so that a shared
    mineral diagnostic absorption is drawn once per mineral rather than
    repeated for every sample.
    """
    if minerals_df is None or minerals_df.empty or features_df is None or features_df.empty:
        return []

    # Collect unique (mineral, approx_wavelength) pairs from matched_wavelengths
    mineral_clusters = {}
    for _, row in minerals_df.iterrows():
        mineral = str(row["mineral"])
        raw_wvls = str(row.get("matched_wavelengths", "")).strip()
        if not raw_wvls:
            continue
        for token in raw_wvls.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                w = float(token)
            except ValueError:
                continue
            if x_lim is not None and not (x_lim[0] <= w <= x_lim[1]):
                continue
            clusters = mineral_clusters.setdefault(mineral, [])
            # Merge wavelengths within tol_nm into a single representative mean
            merged = False
            for c in clusters:
                if abs(np.mean(c) - w) <= tol_nm:
                    c.append(w)
                    merged = True
                    break
            if not merged:
                clusters.append([w])

    lines = []
    for mineral, clusters in mineral_clusters.items():
        for c in clusters:
            lines.append((mineral, float(np.mean(c))))
    lines.sort(key=lambda item: item[1])
    return lines


def plot_spectra(
    spectra_df,
    wavelengths,
    samples=None,
    features_df=None,
    minerals_df=None,
    annotation_mode="none",
    continuum_removed=False,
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
    """Plot one or more reflectance spectra with optional feature or mineral overlays.

    Args:
        spectra_df: Spectra DataFrame with samples as columns.
        wavelengths: 1D wavelength array (nm).
        samples: Optional sample name or list of sample names to plot.
        features_df: Extracted features DataFrame (for ``annotation_mode='features'``).
        minerals_df: Mineral match DataFrame (for ``annotation_mode='minerals'``).
        annotation_mode: Overlay mode: ``'none'``, ``'features'`` (draws
            vertical lines at each detected minimum), or ``'minerals'`` (draws
            one deduplicated, color-coded line per mineral diagnostic feature).
        continuum_removed: Adjusts the Y-axis label.
        xlim: Optional ``(min_nm, max_nm)`` X-axis bounds.
        ylim: Optional ``(min_refl, max_refl)`` Y-axis bounds.
        x_major_tick: Major X-axis tick interval (nm).
        x_minor_tick: Minor X-axis tick interval (nm).
        y_major_tick: Major Y-axis tick interval.
        y_minor_tick: Minor Y-axis tick interval.
        grid: Whether to display major and minor gridlines.
        stack_offset: Vertical offset added between successive spectra.
        reference_lines: Optional list of custom vertical wavelengths (nm).
        title: Optional plot title.
        figsize: Figure size ``(width, height)`` in inches.
        ax: Optional existing ``matplotlib.axes.Axes`` to plot into.
        save_path: Optional output path stem; saves both ``.jpg`` and ``.svg``
            at ``dpi``.
        dpi: Resolution for saved ``.jpg`` output.
        show_legend: Whether to display the legend.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and Axes.
    """
    wvl = np.asarray(wavelengths, dtype=float).flatten()
    if samples is None:
        cols = list(spectra_df.columns)
    elif isinstance(samples, str):
        cols = [samples]
    else:
        cols = list(samples)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colors = _get_palette(len(cols))
    for i, col in enumerate(cols):
        y = spectra_df[col].to_numpy(dtype=float) + i * float(stack_offset)
        ax.plot(wvl, y, label=str(col), color=colors[i], linewidth=1.5)

    x_bounds = xlim if xlim is not None else (float(np.nanmin(wvl)), float(np.nanmax(wvl)))

    mode = str(annotation_mode).lower()
    if mode == "features" and features_df is not None and not features_df.empty:
        sub_f = features_df[features_df["sample"].isin(cols)]
        sub_f = sub_f[(sub_f["wavelength"] >= x_bounds[0]) & (sub_f["wavelength"] <= x_bounds[1])]
        for idx_c, col in enumerate(cols):
            c_feats = sub_f[sub_f["sample"] == col]
            for j, w in enumerate(c_feats["wavelength"].to_numpy(dtype=float)):
                lbl = f"{col} minima" if (j == 0 and len(cols) <= 5) else None
                ax.axvline(w, color=colors[idx_c], linestyle="--", alpha=0.55, linewidth=1.0, label=lbl)

    elif mode == "minerals" and minerals_df is not None and not minerals_df.empty:
        sub_m = minerals_df[minerals_df["sample"].isin(cols)]
        m_lines = _mineral_marker_lines(sub_m, features_df, x_bounds)
        unique_minerals = sorted({m for m, _ in m_lines})
        m_cmap = plt.get_cmap("Dark2")
        m_colors = {m: m_cmap(idx % 8) for idx, m in enumerate(unique_minerals)}
        seen_minerals = set()
        for mineral, w in m_lines:
            lbl = f"{mineral}" if mineral not in seen_minerals else None
            seen_minerals.add(mineral)
            ax.axvline(
                w,
                color=m_colors[mineral],
                linestyle="-.",
                alpha=0.75,
                linewidth=1.2,
                label=lbl,
            )

    if reference_lines is not None:
        for j, rw in enumerate(reference_lines):
            ax.axvline(
                float(rw),
                color="black",
                linestyle=":",
                linewidth=1.1,
                alpha=0.7,
                label="Reference" if j == 0 else None,
            )

    ax.set_xlim(x_bounds)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ylabel = "Continuum-Removed Reflectance" if continuum_removed else "Reflectance"
    if stack_offset != 0.0:
        ylabel += " (offset)"
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13)

    if x_major_tick:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(float(x_major_tick)))
    if x_minor_tick:
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(float(x_minor_tick)))
    if y_major_tick and stack_offset == 0.0:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(float(y_major_tick)))
    if y_minor_tick and stack_offset == 0.0:
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(float(y_minor_tick)))

    if grid:
        ax.grid(True, which="major", alpha=0.4)
        ax.grid(True, which="minor", alpha=0.15)

    if show_legend and (len(cols) <= 15 or mode == "minerals"):
        ax.legend(loc="best", fontsize=9, frameon=True)

    fig.tight_layout()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p.with_suffix(".jpg"), dpi=dpi, bbox_inches="tight")
        fig.savefig(p.with_suffix(".svg"), dpi=dpi, bbox_inches="tight")

    return fig, ax
