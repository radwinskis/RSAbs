"""Unit and integration tests for RSAbs v2.0."""

from pathlib import Path
import unittest
import numpy as np
import pandas as pd

import RSAbs
from RSAbs import (
    SpectralAnalyzer,
    absorptions,
    absorptions_depth,
    build_library_from_spectra,
    continuum_removal,
    extract_spectrum_features,
    filter_features,
    identify_minerals,
    resample_spectra,
    seek_absorptions,
    seek_absorptions_depth,
    smooth_spectra,
    splice_correction,
)


def _gaussian_absorption(wvl, center, depth, fwhm):
    sigma = fwhm / 2.3548200450309493
    return depth * np.exp(-0.5 * ((wvl - center) / sigma) ** 2)


class TestRSAbsCore(unittest.TestCase):
    def setUp(self):
        self.wvl = np.arange(350.0, 2501.0, 1.0)

    def test_synthetic_gaussian_feature_accuracy(self):
        """Sub-band wavelength, depth, FWHM, and symmetry are accurately recovered."""
        center_true = 2205.4  # non-integer wavelength to test parabolic refinement
        depth_true = 0.35
        fwhm_true = 40.0
        cr = 1.0 - _gaussian_absorption(self.wvl, center_true, depth_true, fwhm_true)

        feats = extract_spectrum_features(self.wvl, cr, continuum_removed=True)
        self.assertEqual(len(feats), 1)
        row = feats.iloc[0]
        self.assertAlmostEqual(row["wavelength"], center_true, delta=0.15)
        self.assertAlmostEqual(row["depth"], depth_true, delta=0.005)
        self.assertAlmostEqual(row["fwhm"], fwhm_true, delta=1.0)
        self.assertAlmostEqual(row["asymmetry"], 0.0, delta=0.03)

    def test_asymmetric_feature_sign(self):
        """Asymmetric absorption skewed to longer wavelengths has positive asymmetry."""
        center = 1400.0
        left_sigma = 10.0
        right_sigma = 35.0
        sigma = np.where(self.wvl < center, left_sigma, right_sigma)
        cr = 1.0 - 0.30 * np.exp(-0.5 * ((self.wvl - center) / sigma) ** 2)

        feats = extract_spectrum_features(self.wvl, cr, continuum_removed=True)
        self.assertEqual(len(feats), 1)
        self.assertGreater(feats.iloc[0]["asymmetry"], 0.25)

    def test_continuum_removal_and_normal_reflectance(self):
        """Convex hull continuum removal normalizes sloped continuum accurately."""
        sloped_cont = 0.2 + 0.0002 * self.wvl
        cr_true = 1.0 - _gaussian_absorption(self.wvl, 2200.0, 0.25, 35.0)
        refl = sloped_cont * cr_true
        df = pd.DataFrame({"S1": refl})

        # Direct normal-reflectance extraction
        sa_raw = SpectralAnalyzer(df, self.wvl, continuum_removed=False)
        feats_raw = sa_raw.extract_features()
        self.assertEqual(len(feats_raw), 1)
        self.assertAlmostEqual(feats_raw.iloc[0]["wavelength"], 2200.0, delta=1.5)
        self.assertAlmostEqual(feats_raw.iloc[0]["depth"], 0.25, delta=0.02)

        # Continuum-removed extraction
        sa_cr = sa_raw.continuum_remove()
        self.assertTrue(sa_cr.continuum_removed)
        feats_cr = sa_cr.extract_features()
        self.assertEqual(len(feats_cr), 1)
        self.assertAlmostEqual(feats_cr.iloc[0]["wavelength"], 2200.0, delta=0.5)
        self.assertAlmostEqual(feats_cr.iloc[0]["depth"], 0.25, delta=0.01)

    def test_asd_splice_correction(self):
        """ASD FieldSpec 3 jumps at 1000 nm and 1800 nm are removed."""
        smooth_true = 0.3 + 0.0001 * self.wvl
        jumped = smooth_true.copy()
        jumped[self.wvl <= 1000.0] += 0.05
        jumped[self.wvl > 1800.0] -= 0.04
        df = pd.DataFrame({"ASD1": jumped})

        corr = splice_correction(df, self.wvl, splice_wavelengths=(1000.0, 1800.0), method="offset")
        max_err = np.max(np.abs(corr["ASD1"].to_numpy() - smooth_true))
        self.assertLess(max_err, 1e-3)

    def test_smoothing_and_resampling(self):
        """Smoothing reduces noise and resampling produces expected Landsat 8 / ASTER bands."""
        rng = np.random.default_rng(42)
        clean = 0.4 - _gaussian_absorption(self.wvl, 2200.0, 0.2, 50.0)
        noisy = clean + rng.normal(0.0, 0.01, size=len(self.wvl))
        df = pd.DataFrame({"Noisy": noisy})

        sm = smooth_spectra(df, method="savgol", window_length=15, polyorder=2)
        rmse_raw = np.sqrt(np.mean((noisy - clean) ** 2))
        rmse_sm = np.sqrt(np.mean((sm["Noisy"].to_numpy() - clean) ** 2))
        self.assertLess(rmse_sm, rmse_raw * 0.5)

        l8_df, l8_wvl = resample_spectra(df, self.wvl, target="landsat8")
        self.assertEqual(len(l8_wvl), 7)
        self.assertEqual(list(l8_df.index), ["Coastal", "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"])

        aster_df, aster_wvl = resample_spectra(df, self.wvl, target="aster")
        self.assertEqual(len(aster_wvl), 9)

    def test_feature_filtering_and_library_matching(self):
        """Custom library matching identifies synthetic Kaolinite vs Calcite correctly."""
        kaolinite = 1.0 - (
            _gaussian_absorption(self.wvl, 1414.0, 0.25, 25.0)
            + _gaussian_absorption(self.wvl, 2165.0, 0.15, 22.0)
            + _gaussian_absorption(self.wvl, 2208.0, 0.35, 25.0)
        )
        calcite = 1.0 - (
            _gaussian_absorption(self.wvl, 2340.0, 0.40, 45.0)
            + _gaussian_absorption(self.wvl, 1875.0, 0.08, 30.0)
        )
        lib_df = pd.DataFrame({"Kao_ref": kaolinite, "Cal_ref": calcite})
        lut = build_library_from_spectra(
            lib_df,
            self.wvl,
            mineral_names={"Kao_ref": "Kaolinite", "Cal_ref": "Calcite"},
            continuum_removed=True,
        )

        # Slightly shifted noisy unknown Kaolinite sample
        unknown = 1.0 - (
            _gaussian_absorption(self.wvl, 1415.0, 0.20, 26.0)
            + _gaussian_absorption(self.wvl, 2166.0, 0.12, 22.0)
            + _gaussian_absorption(self.wvl, 2209.0, 0.30, 26.0)
        )
        sa = SpectralAnalyzer(pd.DataFrame({"Sample_A": unknown}), self.wvl, continuum_removed=True)
        feats = sa.filter_features(min_wavelength=2000.0, max_wavelength=2300.0)
        self.assertEqual(len(feats), 2)

        matches = sa.identify_minerals(library=lut, top_n=2)
        self.assertFalse(matches.empty)
        self.assertEqual(matches.iloc[0]["mineral"], "Kaolinite")
        self.assertGreater(matches.iloc[0]["score"], 0.85)

    def test_demo_spectra_and_legacy_compat(self):
        """End-to-end check on demo/demo_spectra.csv and legacy v0.8.1 functions."""
        demo_csv = Path(__file__).resolve().parent.parent / "demo" / "demo_spectra.csv"
        if not demo_csv.exists():
            self.skipTest("demo_spectra.csv not found")

        sa = SpectralAnalyzer(demo_csv, continuum_removed=True)
        self.assertEqual(sa.n_samples, 5)
        self.assertEqual(sa.n_bands, 2151)
        summary = sa.summary()
        self.assertEqual(len(summary), 5)
        self.assertTrue((summary["n_features"] > 0).all())

        # Embedded dual USGS Minerals LUTs (CR and Raw) + mixture/pure modes
        lut_cr = RSAbs.load_usgs_library(continuum_removed=True)
        lut_raw = RSAbs.load_usgs_library(continuum_removed=False)
        self.assertGreater(len(lut_cr), 10000)
        self.assertGreater(len(lut_raw), 5000)

        usgs_mix = sa.identify_minerals(top_n=2, mode="mixture")
        s1_top = usgs_mix[usgs_mix["sample"] == "Spectra 1"]["mineral"].iloc[0]
        s4_top2 = set(usgs_mix[usgs_mix["sample"] == "Spectra 4"]["mineral"].tolist())
        self.assertEqual(s1_top, "Jarosite")
        self.assertIn("Alunite", s4_top2)

        usgs_pure = sa.identify_minerals(top_n=2, mode="pure")
        s1_pure = usgs_pure[usgs_pure["sample"] == "Spectra 1"]["mineral"].iloc[0]
        s4_pure = set(usgs_pure[usgs_pure["sample"] == "Spectra 4"]["mineral"].tolist())
        self.assertEqual(s1_pure, "Jarosite")
        self.assertIn("Alunite", s4_pure)

        # Legacy functions
        df = pd.read_csv(demo_csv)
        wvl_df = df.iloc[:, 0:1]
        spec_df = df.iloc[:, 1:]
        abs_df = absorptions(spec_df, wvl_df, integrity="ASD_CR")
        self.assertEqual(list(abs_df.columns), list(spec_df.columns))
        seek_df = seek_absorptions(abs_df, start_wavelength=800, end_wavelength=1000)
        self.assertGreater(len(seek_df.columns), 0)
        depth_df = absorptions_depth(spec_df, integrity="ASD_CR")
        self.assertEqual(list(depth_df.columns), list(spec_df.columns))
        seek_depth_df = seek_absorptions_depth(spec_df, wvl_df, start_wavelength=800, end_wavelength=1000)
        self.assertGreater(len(seek_depth_df.columns), 0)

    def test_cr_warning_and_suite_completeness(self):
        """Warns when CR data is loaded with continuum_removed=False, and enforces suite coverage."""
        import warnings

        cr_like = 1.0 - _gaussian_absorption(self.wvl, 2200.0, 0.25, 30.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SpectralAnalyzer(pd.DataFrame({"S": cr_like}), self.wvl, continuum_removed=False)
            self.assertTrue(any("continuum-removed" in str(w.message) for w in caught))

        # A 10-feature reference mineral should be rejected when only 2 features match
        ref_wvls = [500, 650, 900, 1200, 1410, 1480, 1750, 1920, 2210, 2340]
        ref_lut = pd.DataFrame(
            {
                "mineral": ["ComplexMin"] * 10,
                "spectrum_id": ["ComplexMin_ref"] * 10,
                "wavelength": ref_wvls,
                "depth": [0.3, 0.25, 0.2, 0.1, 0.4, 0.15, 0.15, 0.5, 0.35, 0.25],
                "fwhm": [30.0] * 10,
                "asymmetry": [0.0] * 10,
                "area": [5.0] * 10,
                "rank": list(range(1, 11)),
                "n_features": [10] * 10,
            }
        )
        obs_feats = pd.DataFrame(
            {
                "sample": ["Obs1", "Obs1"],
                "wavelength": [1410.0, 1920.0],
                "depth": [0.2, 0.3],
                "fwhm": [30.0, 40.0],
                "asymmetry": [0.0, 0.0],
            }
        )
        matches = identify_minerals(obs_feats, library=ref_lut, min_ref_coverage=0.5)
        self.assertTrue(matches.empty)

    def test_group_discrimination_clays_carbonates_fe(self):
        """Stage 2 tie-breaking separates Al-OH clays, carbonates, and Fe3+ oxides."""
        # 1) Kaolinite (2165 + 2208 doublet) vs Montmorillonite (deep 1910, no 2348) vs Muscovite (2200 + 2348, shallow 1910)
        kao = pd.DataFrame(
            {
                "sample": ["Kao"] * 6,
                "wavelength": [1395.0, 1414.0, 2165.0, 2208.0, 2323.0, 2382.0],
                "depth": [0.18, 0.25, 0.18, 0.35, 0.08, 0.12],
                "fwhm": [20.0, 22.0, 22.0, 25.0, 25.0, 25.0],
                "asymmetry": [0.0] * 6,
            }
        )
        res_kao = identify_minerals(
            kao,
            continuum_removed=True,
            include_minerals=["Kaolinite", "Muscovite", "Montmorillonite", "Illite"],
            top_n=1,
        )
        self.assertEqual(res_kao.iloc[0]["mineral"], "Kaolinite")

        # 2) Calcite (2340 nm) vs Aragonite (2314 nm)
        cal = pd.DataFrame(
            {
                "sample": ["Cal", "Cal", "Cal"],
                "wavelength": [1875.0, 1995.0, 2340.0],
                "depth": [0.05, 0.04, 0.35],
                "fwhm": [25.0, 25.0, 42.0],
                "asymmetry": [0.0, 0.0, 0.0],
            }
        )
        res_cal = identify_minerals(
            cal,
            continuum_removed=True,
            include_minerals=["Calcite", "Aragonite", "Dolomite"],
            top_n=1,
        )
        self.assertEqual(res_cal.iloc[0]["mineral"], "Calcite")

    def test_visualization_features_and_minerals(self):
        """plot() renders spectra with feature or deduplicated mineral lines and saves jpg/svg."""
        import tempfile
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        demo_csv = Path(__file__).resolve().parent.parent / "demo" / "demo_spectra.csv"
        if not demo_csv.exists():
            self.skipTest("demo_spectra.csv not found")

        sa = SpectralAnalyzer(demo_csv, continuum_removed=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "demo_minerals_plot"
            fig, ax = sa.plot(
                annotation_mode="minerals",
                xlim=(380, 2480),
                ylim=(0.4, 1.05),
                save_path=out,
            )
            self.assertTrue(out.with_suffix(".jpg").exists())
            self.assertTrue(out.with_suffix(".svg").exists())
            plt.close(fig)

            fig2, ax2 = sa.plot(samples=["Spectra 1", "Spectra 4"], annotation_mode="features")
            self.assertEqual(len(ax2.lines) > 2, True)
            plt.close(fig2)

    def test_anhydrous_water_downweight_aragonite(self):
        """Anhydrous minerals deprioritize adsorbed H2O bands in diagnostic ranking."""
        from RSAbs.library import _apply_reference_priors, load_usgs_library

        lib = load_usgs_library(continuum_removed=True)
        priors_on = _apply_reference_priors(lib, bad_bands=None, downweight_anhydrous_water=True)
        ar = priors_on[priors_on["mineral"] == "Aragonite"].copy()
        ar["imp"] = ar["depth"] * ar["_diag_mult"]
        top_wvl = float(ar.sort_values("imp", ascending=False)["wavelength"].iloc[0])
        self.assertAlmostEqual(top_wvl, 2315.186, places=2)

    def test_bad_bands_reference_filtering_aragonite(self):
        """bad_bands='default' filters atmospheric H2O bands from reference LUT."""
        import pandas as pd
        from RSAbs.library import identify_minerals

        obs = pd.DataFrame(
            {
                "sample": ["s1", "s1"],
                "wavelength": [2315.2, 1443.4],
                "depth": [0.08, 0.03],
                "fwhm": [30.0, 25.0],
                "asymmetry": [0.0, 0.0],
            }
        )
        res = identify_minerals(
            obs,
            continuum_removed=True,
            include_minerals=["Aragonite"],
            bad_bands="default",
            min_score=0.25,
        )
        self.assertFalse(res.empty)
        self.assertEqual(res.iloc[0]["mineral"], "Aragonite")

    def test_flag_vswir_transparent_and_generalize_minerals(self):
        """vswir_transparent flags featureless minerals and generalize_minerals collapses sub-species."""
        import pandas as pd
        from RSAbs.library import identify_minerals, load_usgs_library

        lib = load_usgs_library(continuum_removed=True)
        qtz = lib[lib["mineral"] == "Quartz"].iloc[:2].copy()
        obs_qtz = pd.DataFrame(
            {
                "sample": ["s1"] * len(qtz),
                "wavelength": qtz["wavelength"].to_numpy(float),
                "depth": qtz["depth"].to_numpy(float),
                "fwhm": [30.0] * len(qtz),
                "asymmetry": [0.0] * len(qtz),
            }
        )
        res_qtz = identify_minerals(
            obs_qtz,
            continuum_removed=True,
            include_minerals=["Quartz"],
            flag_vswir_transparent=True,
            min_ref_coverage=0.1,
            require_top_diagnostic=False,
            min_score=0.1,
        )
        self.assertFalse(res_qtz.empty)
        self.assertTrue(bool(res_qtz.iloc[0]["vswir_transparent"]))

        alu_sub = lib[lib["mineral"] == "Alunite0.35K + .65Na"].iloc[:3].copy()
        obs_alu = pd.DataFrame(
            {
                "sample": ["s2"] * len(alu_sub),
                "wavelength": alu_sub["wavelength"].to_numpy(float),
                "depth": alu_sub["depth"].to_numpy(float),
                "fwhm": [30.0] * len(alu_sub),
                "asymmetry": [0.0] * len(alu_sub),
            }
        )
        res_alu = identify_minerals(
            obs_alu,
            continuum_removed=True,
            include_minerals=["Alunite0.35K + .65Na", "Alunite"],
            generalize_minerals=True,
            min_ref_coverage=0.2,
            require_top_diagnostic=False,
            min_score=0.2,
        )
        self.assertFalse(res_alu.empty)
        self.assertEqual(res_alu.iloc[0]["mineral"], "Alunite")
        self.assertFalse(bool(res_alu.iloc[0]["vswir_transparent"]))


if __name__ == "__main__":
    unittest.main()
