"""Scalar widths in FluxBinner."""

import numpy as np

from taurex.binning import FluxBinner


def test_scalar_width():
    """A documented scalar width is used for every bin."""
    grid = np.linspace(1000.0, 2000.0, 11)
    binner = FluxBinner(wngrid=grid, wngrid_width=50.0)
    native = np.linspace(900.0, 2100.0, 500)
    np.testing.assert_allclose(binner.bindown(native, np.ones(500))[1], 1.0)
    np.testing.assert_allclose(binner.bindown(native, np.ones(500))[3], 50.0)
