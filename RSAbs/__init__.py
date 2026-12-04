"""RSAbs: Reflectance Spectroscopy Absorption Detection & Mineral Identification."""

from .compat import (
    absorptions,
    absorptions_depth,
    seek_absorptions,
    seek_absorptions_depth,
)
from .core import RSAbs, SpectralAnalyzer
from .features import (
    extract_features,
    extract_spectrum_features,
    filter_features,
)
from .library import (
    ADSORBED_WATER_WINDOWS,
    ANHYDROUS_MINERALS,
    ENVIRONMENT_PRESETS,
    PARENT_MINERAL_MAP,
    VSWIR_TRANSPARENT_MINERALS,
    build_library_from_spectra,
    identify_minerals,
    list_environments,
    list_usgs_minerals,
    load_usgs_library,
)
from .preprocessing import (
    DEFAULT_BAD_BANDS,
    SENSOR_PRESETS,
    continuum_removal,
    mask_bands,
    resample_spectra,
    smooth_spectra,
    splice_correction,
)
from .viewer import RSAbsViewer, launch_viewer
from .visualization import plot_spectra

__version__ = "2.1.0"

__all__ = [
    "RSAbs",
    "SpectralAnalyzer",
    "continuum_removal",
    "splice_correction",
    "smooth_spectra",
    "mask_bands",
    "resample_spectra",
    "SENSOR_PRESETS",
    "DEFAULT_BAD_BANDS",
    "ADSORBED_WATER_WINDOWS",
    "ANHYDROUS_MINERALS",
    "VSWIR_TRANSPARENT_MINERALS",
    "PARENT_MINERAL_MAP",
    "extract_spectrum_features",
    "extract_features",
    "filter_features",
    "ENVIRONMENT_PRESETS",
    "list_environments",
    "list_usgs_minerals",
    "load_usgs_library",
    "build_library_from_spectra",
    "identify_minerals",
    "plot_spectra",
    "launch_viewer",
    "RSAbsViewer",
    "absorptions",
    "absorptions_depth",
    "seek_absorptions",
    "seek_absorptions_depth",
]
