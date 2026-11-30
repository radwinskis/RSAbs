"""Build embedded USGS Spectral Library v7 (splib07a) Minerals lookup tables.

Generates two separate feature lookup tables for like-to-like mineral matching:
1. ``RSAbs/data/usgs_minerals_lut_cr.csv.gz`` (continuum-removed reflectance)
2. ``RSAbs/data/usgs_minerals_lut_raw.csv.gz`` (non-continuum-removed reflectance)

Usage:
    python scripts/build_usgs_library.py [--input path/to/usgs_splib07.parquet]
"""

import argparse
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RSAbs.features import extract_spectrum_features
from RSAbs.preprocessing import continuum_removal

OPENSPECLIB_USGS_URL = (
    "https://github.com/null-jones/openspeclib/releases/download/v0.2.0/usgs_splib07.parquet"
)
DATA_DIR = _REPO_ROOT / "RSAbs" / "data"


def build_usgs_minerals_lut(
    parquet_path,
    output_path,
    continuum_removed=True,
    vswir_range=(350.0, 2500.0),
    feature_range=(380.0, 2480.0),
    min_depth=0.01,
    min_prominence=0.005,
):
    """Process USGS splib07a mineral spectra into an absorption feature LUT.

    Args:
        parquet_path: Path to ``usgs_splib07.parquet``.
        output_path: Destination ``.csv.gz`` file path.
        continuum_removed: If True, applies upper convex hull continuum removal
            before feature extraction. If False, extracts features directly from
            raw reflectance using local-continuum baselines.
        vswir_range: Wavelength window (nm) for spectrum subsetting.
        feature_range: Wavelength window (nm) retained in the output LUT.
        min_depth: Minimum absorption depth (0-1) required to retain a feature.
        min_prominence: Minimum prominence passed to ``scipy.signal.find_peaks``.

    Returns:
        pd.DataFrame: The generated mineral absorption feature lookup table.
    """
    df = pd.read_parquet(parquet_path)
    minerals = df[
        (df["material_category"] == "mineral") & (df["quantity"] == "reflectance")
    ].copy()

    rows = []
    processed_spectra = 0

    for _, rec in minerals.iterrows():
        wvl = np.asarray(rec["wavelengths"], dtype=float)
        if str(rec["wavelength_unit"]).lower() == "um":
            wvl = wvl * 1000.0
        vals = np.asarray(rec["values"], dtype=float)

        valid = (
            np.isfinite(wvl)
            & np.isfinite(vals)
            & (vals >= 0.0)
            & (vals <= 1.5)
            & (wvl >= vswir_range[0])
            & (wvl <= vswir_range[1])
        )
        if np.sum(valid) < 50:
            continue

        wv = wvl[valid]
        yv = vals[valid]
        order = np.argsort(wv)
        wv = wv[order]
        yv = yv[order]

        if continuum_removed:
            spec_df = pd.DataFrame({"spec": yv})
            cr_df, _ = continuum_removal(spec_df, wv, method="convex_hull")
            signal = cr_df["spec"].to_numpy()
        else:
            signal = yv

        feats = extract_spectrum_features(
            wv,
            signal,
            continuum_removed=continuum_removed,
            min_depth=min_depth,
            min_prominence=min_prominence,
            min_distance_nm=15.0,
            min_width_nm=4.0,
            refine_wavelength=True,
        )
        if feats.empty:
            continue

        feats = feats[
            (feats["wavelength"] >= feature_range[0])
            & (feats["wavelength"] <= feature_range[1])
        ].copy()
        if feats.empty:
            continue

        feats = feats.sort_values("depth", ascending=False).reset_index(drop=True)
        n_feat = len(feats)
        processed_spectra += 1

        for rank_idx, f in feats.iterrows():
            rows.append(
                {
                    "mineral": str(rec["material_name"]),
                    "spectrum_id": str(rec["original_id"]),
                    "instrument": str(rec.get("measurement_instrument", "")),
                    "wavelength": round(float(f["wavelength"]), 3),
                    "depth": round(float(f["depth"]), 5),
                    "fwhm": round(float(f["fwhm"]), 3),
                    "asymmetry": round(float(f["asymmetry"]), 4),
                    "area": round(float(f["area"]), 4),
                    "rank": int(rank_idx + 1),
                    "n_features": int(n_feat),
                }
            )

    lut = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lut.to_csv(output_path, index=False, compression="gzip")

    mode_lbl = "CR" if continuum_removed else "RAW"
    print(
        f"Built USGS Minerals LUT ({mode_lbl}): {len(lut)} features across "
        f"{processed_spectra} spectra ({lut['mineral'].nunique()} unique minerals) "
        f"-> {output_path} ({output_path.stat().st_size / 1024:.1f} KB)"
    )
    return lut


def main():
    parser = argparse.ArgumentParser(
        description="Build dual CR and Raw USGS splib07a Minerals LUTs for RSAbs."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to local usgs_splib07.parquet")
    parser.add_argument("--output-dir", type=str, default=str(DATA_DIR), help="Output directory")
    args = parser.parse_args()

    if args.input is not None:
        parquet_path = Path(args.input)
    else:
        parquet_path = _REPO_ROOT / "usgs_splib07_tmp.parquet"
        if not parquet_path.exists():
            print(f"Downloading {OPENSPECLIB_USGS_URL} ...")
            urllib.request.urlretrieve(OPENSPECLIB_USGS_URL, parquet_path)

    out_dir = Path(args.output_dir)
    build_usgs_minerals_lut(
        parquet_path, output_path=out_dir / "usgs_minerals_lut_cr.csv.gz", continuum_removed=True
    )
    build_usgs_minerals_lut(
        parquet_path, output_path=out_dir / "usgs_minerals_lut_raw.csv.gz", continuum_removed=False
    )


if __name__ == "__main__":
    main()
