"""Exponential interpolation with zero opacities."""

import numpy as np

from taurex.util.math import interp_exp_and_lin
from taurex.util.math import interp_exp_only


def test_zero_opacity_is_finite():
    """A zero at one temperature must not give NaN."""
    low, high = np.array([0.0, 1.0, 0.0]), np.array([2.0, 4.0, 0.0])
    one = interp_exp_only(low, high, 1500.0, 1000.0, 2000.0)
    two = interp_exp_and_lin(low, high, low, high, 1500.0, 1000.0, 2000.0, 0.5, 0, 1)
    np.testing.assert_allclose(one, [1.0, 4 ** (2 / 3), 0.0])
    np.testing.assert_allclose(two, one)
