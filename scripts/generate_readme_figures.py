"""Generate publication-quality figures for README.md using RSAbs."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RSAbs import (
    SpectralAnalyzer,
    continuum_removal,
    extract_spectrum_features,
    resample_spectra,
    splice_correction,
)

OUT_DIR = _REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _gauss(w, c, d, fwhm):
    s = fwhm / 2.3548200450309493
    return d * np.exp(-0.5 * ((w - c) / s) ** 2)


def make_fig1_preprocessing():
    w = np.arange(350.0, 2501.0, 1.0)
    cont_true = 0.25 + 0.00018 * w - 0.00000004 * (w - 1400.0) ** 2
    cr_true = 1.0 - (
        _gauss(w, 1447.0, 0.35, 55.0)
        + _gauss(w, 1749.0, 0.16, 45.0)
        + _gauss(w, 1943.0, 0.52, 70.0)
        + _gauss(w, 2215.0, 0.22, 50.0)
    )
    clean = cont_true * cr_true
    raw_jumped = clean.copy()
    raw_jumped[w <= 1000.0] += 0.045
    raw_jumped[w > 1800.0] -= 0.035

    df_raw = pd.DataFrame({"Sample": raw_jumped})
    df_corr = splice_correction(df_raw, w, method="offset")
    df_cr, df_hull = continuum_removal(df_corr, w, method="convex_hull")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

    ax1.plot(w, df_raw["Sample"], color="salmon", linewidth=1.3, linestyle="--", label="Raw ASD (with 1000/1800 nm splices)")
    ax1.plot(w, df_corr["Sample"], color="darkslategrey", linewidth=1.6, label="Splice-Corrected Reflectance")
    ax1.plot(w, df_hull["Sample"], color="darkcyan", linewidth=1.4, linestyle=":", label="Upper Convex Hull Continuum")
    ax1.axvline(1000, color="peru", linestyle=":", alpha=0.6)
    ax1.axvline(1800, color="peru", linestyle=":", alpha=0.6)
    ax1.set_ylabel("Reflectance", fontsize=11)
    ax1.set_title("Step 1: ASD Splice Correction & Upper Convex Hull Continuum", fontsize=12)
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.35)

    ax2.plot(w, df_cr["Sample"], color="darkcyan", linewidth=1.6, label="Continuum-Removed (R / C)")
    ax2.axhline(1.0, color="darkslategrey", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Wavelength (nm)", fontsize=11)
    ax2.set_ylabel("Continuum-Removed", fontsize=11)
    ax2.set_title("Step 2: Normalized Continuum-Removed Spectrum (Clark & Roush, 1984)", fontsize=12)
    ax2.set_xlim(350, 2500)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(200))
    ax2.xaxis.set_minor_locator(ticker.MultipleLocator(50))
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_preprocessing.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_feature_geometry():
    w = np.arange(2080.0, 2361.0, 1.0)
    center = 2205.4
    sigma = np.where(w < center, 13.0, 26.0)
    cr = 1.0 - 0.36 * np.exp(-0.5 * ((w - center) / sigma) ** 2)
    # Add subtle realistic shoulders at ~2158 nm and ~2312 nm so find_peaks bases sit at visual shoulders
    cr += 0.002 * np.exp(-0.5 * ((w - 2158.0) / 8.0) ** 2)
    cr += 0.002 * np.exp(-0.5 * ((w - 2312.0) / 10.0) ** 2)
    cr = np.minimum(cr, 1.0)

    feats = extract_spectrum_features(w, cr, continuum_removed=True)
    f = feats.iloc[0]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(w, cr, color="darkslategrey", linewidth=2.0, label="Continuum-Removed Spectrum")
    ax.axhline(1.0, color="cadetblue", linestyle=":", linewidth=1.2, label="Continuum = 1.0")

    # Shade left and right areas for asymmetry
    left_m = (w >= f["left_shoulder"]) & (w <= f["wavelength"])
    right_m = (w >= f["wavelength"]) & (w <= f["right_shoulder"])
    ax.fill_between(w[left_m], cr[left_m], 1.0, color="darkcyan", alpha=0.20, label="Left Area (A_L)")
    ax.fill_between(w[right_m], cr[right_m], 1.0, color="coral", alpha=0.20, label=f"Right Area (A_R), Asym = {f['asymmetry']:+.2f}")

    # Depth arrow
    y_min = 1.0 - f["depth"]
    ax.annotate(
        "",
        xy=(f["wavelength"], y_min),
        xytext=(f["wavelength"], 1.0),
        arrowprops=dict(arrowstyle="<->", color="peru", lw=2.0),
    )
    ax.text(f["wavelength"] + 4, 1.0 - 0.5 * f["depth"], f"Depth = {f['depth']:.3f}\nλ_min = {f['wavelength']:.2f} nm", color="peru", fontsize=9.5, fontweight="bold")

    # FWHM line
    half_y = 1.0 - 0.5 * f["depth"]
    ax.hlines(half_y, f["wavelength"] - 0.33 * f["fwhm"], f["wavelength"] + 0.67 * f["fwhm"], colors="forestgreen", linestyles="--", linewidth=2.0, label=f"FWHM = {f['fwhm']:.1f} nm")

    ax.scatter([f["left_shoulder"], f["right_shoulder"]], [1.0, 1.0], color="darkslategrey", zorder=5, s=55, label=f"Shoulders ({f['left_shoulder']:.0f}, {f['right_shoulder']:.0f} nm)")
    ax.set_xlim(2110, 2350)
    ax.set_ylim(0.58, 1.04)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(10))
    ax.set_xlabel("Wavelength (nm)", fontsize=11)
    ax.set_ylabel("Continuum-Removed Reflectance", fontsize=11)
    ax.set_title("Sub-Band Absorption Feature Parameterization (Rodger et al., 2012; van der Meer, 2004)", fontsize=11.5)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_feature_geometry.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_demo_minerals():
    sa = SpectralAnalyzer(_REPO_ROOT / "demo" / "demo_spectra.csv", continuum_removed=True)
    fig, ax = sa.plot(
        annotation_mode="minerals",
        top_n_minerals=1,
        xlim=(380, 2480),
        ylim=(0.45, 1.03),
        title="Demo Spectra with Deduplicated USGS Mineral Diagnostic Lines",
        figsize=(11, 5.2),
    )
    fig.savefig(OUT_DIR / "fig3_demo_minerals.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_resampling():
    w = np.arange(350.0, 2501.0, 1.0)
    refl = 0.45 - (
        _gauss(w, 880.0, 0.14, 120.0)
        + _gauss(w, 1415.0, 0.18, 35.0)
        + _gauss(w, 2208.0, 0.25, 45.0)
    )
    df = pd.DataFrame({"ASD_1nm": refl})
    aster_df, aster_w = resample_spectra(df, w, target="aster")
    l8_df, l8_w = resample_spectra(df, w, target="landsat8")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(w, refl, color="darkslategrey", linewidth=1.4, label="ASD FieldSpec 3 (1 nm)")
    ax.plot(aster_w, aster_df["ASD_1nm"], "o-", color="darkcyan", markersize=6, linewidth=1.4, label="ASTER (9 bands, Gaussian SRF)")
    ax.plot(l8_w, l8_df["ASD_1nm"], "s--", color="coral", markersize=6, linewidth=1.4, label="Landsat 8 OLI (7 bands, Gaussian SRF)")
    ax.set_xlim(350, 2500)
    ax.set_ylim(0.15, 0.50)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(200))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(50))
    ax.set_xlabel("Wavelength (nm)", fontsize=11)
    ax.set_ylabel("Reflectance", fontsize=11)
    ax.set_title("Gaussian Spectral Response Function (SRF) Resampling", fontsize=12)
    ax.legend(loc="lower left", fontsize=9.5)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_resampling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_preprocessing()
    make_fig2_feature_geometry()
    make_fig3_demo_minerals()
    make_fig4_resampling()
    print("Generated 4 README figures in", OUT_DIR)
