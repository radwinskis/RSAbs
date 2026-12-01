"""Interactive standalone desktop viewer for RSAbs (Tkinter + Matplotlib).

Can be launched directly from Python via ``SpectralAnalyzer.launch_viewer()``
or ``RSAbs.launch_viewer()``, or from the command line:

    rsabs-viewer [path/to/spectra.csv]
    python -m RSAbs.viewer [path/to/spectra.csv]
"""

import argparse

import matplotlib.pyplot as plt

from .core import SpectralAnalyzer
from .visualization import plot_spectra


def _import_tk():
    """Lazy-import Tkinter and Matplotlib TkAgg backend so headless Linux imports succeed."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    except ImportError as exc:
        raise ImportError(
            "The RSAbs desktop viewer requires Tkinter and a working display/X11 library. "
            "Use sa.plot() for headless/notebook environments."
        ) from exc
    return tk, filedialog, messagebox, ttk, FigureCanvasTkAgg, NavigationToolbar2Tk


class RSAbsViewer:
    """Interactive Tkinter + Matplotlib desktop application for RSAbs spectra."""

    def __init__(self, master, analyzer=None):
        tk, filedialog, messagebox, ttk, FigureCanvasTkAgg, NavigationToolbar2Tk = _import_tk()
        self._tk = tk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self._ttk = ttk
        self._FigureCanvasTkAgg = FigureCanvasTkAgg
        self._NavigationToolbar2Tk = NavigationToolbar2Tk

        self.master = master
        self.master.title("RSAbs Spectral Viewer")
        self.master.geometry("1180x720")

        self.analyzer = analyzer
        self.features_df = None
        self.minerals_df = None
        self.spectrum_index = 0

        self._build_ui()
        if self.analyzer is not None:
            self._sync_bounds_from_analyzer()
            self.redraw()

    def _build_ui(self):
        tk = self._tk
        ttk = self._ttk
        outer = ttk.Frame(self.master, padding=6)
        outer.pack(fill=tk.BOTH, expand=True)

        # Left panel: plot + toolbar + bottom navigation
        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(9, 5.5))
        self.canvas = self._FigureCanvasTkAgg(self.fig, master=left)
        self.toolbar = self._NavigationToolbar2Tk(self.canvas, left)
        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        nav = ttk.Frame(left, padding=(0, 6, 0, 0))
        nav.pack(side=tk.BOTTOM, fill=tk.X)

        ttk.Button(nav, text="Load CSV...", command=self.open_csv).pack(side=tk.LEFT, padx=3)
        ttk.Button(nav, text="Export JPG+SVG...", command=self.export_plot).pack(side=tk.LEFT, padx=3)

        self.status_var = tk.StringVar(value="Ready. Load a CSV or pass a SpectralAnalyzer.")
        ttk.Label(nav, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

        ttk.Button(nav, text="Next >", command=self.on_next).pack(side=tk.RIGHT, padx=3)
        ttk.Button(nav, text="< Previous", command=self.on_prev).pack(side=tk.RIGHT, padx=3)

        # Right panel: controls
        right = ttk.LabelFrame(outer, text="Plot & Analysis Controls", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))

        row = 0
        ttk.Label(right, text="Display Mode:").grid(row=row, column=0, sticky="w", pady=2)
        self.mode_var = tk.StringVar(value="Multiple")
        mode_cb = ttk.Combobox(right, textvariable=self.mode_var, values=["Single", "Multiple"], state="readonly", width=12)
        mode_cb.grid(row=row, column=1, sticky="ew", pady=2)
        mode_cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        row += 1
        ttk.Label(right, text="# Spectra:").grid(row=row, column=0, sticky="w", pady=2)
        self.n_spec_var = tk.IntVar(value=5)
        ttk.Spinbox(right, from_=1, to=50, textvariable=self.n_spec_var, width=10, command=self.redraw).grid(row=row, column=1, sticky="ew", pady=2)

        row += 1
        ttk.Label(right, text="Overlay:").grid(row=row, column=0, sticky="w", pady=2)
        self.overlay_var = tk.StringVar(value="None")
        ov_cb = ttk.Combobox(right, textvariable=self.overlay_var, values=["None", "Features", "Minerals"], state="readonly", width=12)
        ov_cb.grid(row=row, column=1, sticky="ew", pady=2)
        ov_cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        row += 1
        self.cr_var = tk.BooleanVar(value=False if self.analyzer is None else self.analyzer.continuum_removed)
        ttk.Checkbutton(right, text="Input is Continuum-Removed", variable=self.cr_var, command=self._on_cr_toggle).grid(row=row, column=0, columnspan=2, sticky="w", pady=4)

        row += 1
        ttk.Separator(right, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)

        bounds = [
            ("X min (nm):", "xmin_var", 350.0),
            ("X max (nm):", "xmax_var", 2500.0),
            ("Y min:", "ymin_var", 0.0),
            ("Y max:", "ymax_var", 1.05),
            ("X major tick:", "xmaj_var", 200.0),
            ("X minor tick:", "xminor_var", 50.0),
            ("Stack offset:", "offset_var", 0.0),
        ]
        for label_txt, attr, default_val in bounds:
            row += 1
            ttk.Label(right, text=label_txt).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.DoubleVar(value=default_val)
            setattr(self, attr, var)
            entry = ttk.Entry(right, textvariable=var, width=12)
            entry.grid(row=row, column=1, sticky="ew", pady=2)
            entry.bind("<Return>", lambda e: self.redraw())

        row += 1
        self.grid_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Show Grid", variable=self.grid_var, command=self.redraw).grid(row=row, column=0, columnspan=2, sticky="w", pady=3)

        row += 1
        self.ref_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Reference Line (nm):", variable=self.ref_var, command=self.redraw).grid(row=row, column=0, sticky="w", pady=2)
        self.ref_wvl_var = tk.DoubleVar(value=2200.0)
        ref_entry = ttk.Entry(right, textvariable=self.ref_wvl_var, width=12)
        ref_entry.grid(row=row, column=1, sticky="ew", pady=2)
        ref_entry.bind("<Return>", lambda e: self.redraw())

        row += 1
        ttk.Button(right, text="Apply / Redraw", command=self.redraw).grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        row += 1
        ttk.Button(right, text="Reset Bounds", command=self._reset_bounds).grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)

    def _sync_bounds_from_analyzer(self):
        if self.analyzer is None:
            return
        self.xmin_var.set(float(self.analyzer.wavelengths.min()))
        self.xmax_var.set(float(self.analyzer.wavelengths.max()))
        ymin = float(self.analyzer.spectra.min().min())
        ymax = float(self.analyzer.spectra.max().max())
        self.ymin_var.set(round(max(0.0, ymin - 0.02), 3))
        self.ymax_var.set(round(ymax + 0.03, 3))
        self.cr_var.set(self.analyzer.continuum_removed)

    def _reset_bounds(self):
        self._sync_bounds_from_analyzer()
        self.redraw()

    def _on_cr_toggle(self):
        if self.analyzer is not None:
            self.analyzer.continuum_removed = bool(self.cr_var.get())
            self.analyzer.features_ = None
            self.features_df = None
            self.minerals_df = None
        self.redraw()

    def _on_mouse_move(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            self.status_var.set(f"Wavelength: {event.xdata:.1f} nm  |  Reflectance: {event.ydata:.4f}")

    def open_csv(self):
        path = self._filedialog.askopenfilename(
            title="Open Spectra CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.analyzer = SpectralAnalyzer(path, continuum_removed=bool(self.cr_var.get()))
            self.features_df = None
            self.minerals_df = None
            self.spectrum_index = 0
            self._sync_bounds_from_analyzer()
            self.redraw()
        except Exception as exc:
            self._messagebox.showerror("Error loading CSV", str(exc))

    def export_plot(self):
        path = self._filedialog.asksaveasfilename(
            title="Save Plot (saves .jpg and .svg at 300 DPI)",
            defaultextension=".jpg",
            filetypes=[("JPEG / SVG", "*.jpg")],
        )
        if not path:
            return
        self.redraw(save_path=path)
        self.status_var.set(f"Saved {path} (.jpg and .svg at 300 DPI)")

    def on_prev(self):
        step = 1 if self.mode_var.get() == "Single" else max(1, int(self.n_spec_var.get()))
        self.spectrum_index = max(0, self.spectrum_index - step)
        self.redraw()

    def on_next(self):
        if self.analyzer is None:
            return
        step = 1 if self.mode_var.get() == "Single" else max(1, int(self.n_spec_var.get()))
        max_start = max(0, self.analyzer.n_samples - step)
        self.spectrum_index = min(max_start, self.spectrum_index + step)
        self.redraw()

    def redraw(self, save_path=None):
        if self.analyzer is None:
            return
        self.ax.clear()

        n_show = 1 if self.mode_var.get() == "Single" else max(1, int(self.n_spec_var.get()))
        cols = self.analyzer.sample_names[self.spectrum_index : self.spectrum_index + n_show]

        overlay = self.overlay_var.get().lower()
        if overlay in {"features", "minerals"} and self.features_df is None:
            self.features_df = self.analyzer.extract_features()
        if overlay == "minerals" and self.minerals_df is None:
            self.minerals_df = self.analyzer.identify_minerals(top_n=1)

        ref_lines = [float(self.ref_wvl_var.get())] if self.ref_var.get() else None
        plot_spectra(
            self.analyzer.spectra,
            self.analyzer.wavelengths,
            samples=cols,
            features_df=self.features_df,
            minerals_df=self.minerals_df,
            annotation_mode=overlay,
            continuum_removed=self.analyzer.continuum_removed,
            xlim=(float(self.xmin_var.get()), float(self.xmax_var.get())),
            ylim=(float(self.ymin_var.get()), float(self.ymax_var.get())),
            x_major_tick=float(self.xmaj_var.get()),
            x_minor_tick=float(self.xminor_var.get()),
            grid=bool(self.grid_var.get()),
            stack_offset=float(self.offset_var.get()),
            reference_lines=ref_lines,
            ax=self.ax,
            save_path=save_path,
        )
        self.canvas.draw()


def launch_viewer(spectra=None, continuum_removed=False, **kwargs):
    """Launch the interactive RSAbs desktop viewer window.

    Parameters
    ----------
    spectra : SpectralAnalyzer, str, Path, pd.DataFrame, or None, optional
        Dataset to display immediately on launch.
    continuum_removed : bool, default False
        Passed to ``SpectralAnalyzer`` if ``spectra`` is a file path or DataFrame.
    **kwargs
        Additional keyword arguments passed to ``SpectralAnalyzer``.
    """
    if spectra is None:
        analyzer = None
    elif isinstance(spectra, SpectralAnalyzer):
        analyzer = spectra
    else:
        analyzer = SpectralAnalyzer(spectra, continuum_removed=continuum_removed, **kwargs)

    tk, *_ = _import_tk()
    root = tk.Tk()
    RSAbsViewer(root, analyzer=analyzer)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Launch the RSAbs interactive spectral viewer.")
    parser.add_argument("csv", nargs="?", default=None, help="Optional path to a spectra CSV file.")
    parser.add_argument("--cr", action="store_true", help="Flag input spectra as continuum-removed.")
    args = parser.parse_args()
    launch_viewer(args.csv, continuum_removed=args.cr)


if __name__ == "__main__":
    main()
