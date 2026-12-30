"""Tests for wide photometric bin edges in ArraySpectrum."""

import numpy as np

from taurex.data.spectrum import ArraySpectrum


def test_array_spectrum_binner_uses_exact_wavelength_edges():
    """Wide bins map to exact [wl - dwl/2, wl + dwl/2] edges in wavenumber."""
    spec = ArraySpectrum(np.array([[3.6, 1.0, 0.1, 0.75], [4.5, 1.0, 0.1, 1.0]]))
    binner = spec.create_binner()
    edges_hi_wn = binner._bin_centers + binner._bin_widths / 2
    edges_lo_wn = binner._bin_centers - binner._bin_widths / 2
    wl_lo = 10000.0 / edges_hi_wn
    wl_hi = 10000.0 / edges_lo_wn
    np.testing.assert_allclose(wl_lo, [4.0, 3.225], rtol=1e-12)
    np.testing.assert_allclose(wl_hi, [5.0, 3.975], rtol=1e-12)
