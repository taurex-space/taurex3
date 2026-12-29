"""Tests for the H- opacity."""

import numpy as np

from taurex.contributions import HydrogenIon


def test_bound_free_coefficients_john_1988():
    """The f(lambda) series of John (1988), eq. 5, has six terms."""
    wavelength = np.array([0.4, 0.8, 1.2, 1.6])
    x = np.sqrt(1 / wavelength - 1 / 1.6419)
    coeffs = [152.519, 49.534, -118.858, 92.536, -34.194, 4.982]
    np.testing.assert_allclose(
        HydrogenIon().f(wavelength), np.polynomial.polynomial.polyval(x, coeffs)
    )


def test_free_free_coefficients_john_1988():
    """The free-free table reproduces John (1988), Table 3a (C_5 = 8624.97)."""
    wavelength = np.array([0.4, 0.8, 1.5, 2.0, 5.0])
    hminus = HydrogenIon()
    hminus.precalc_k_ff(wavelength)
    c_3a = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2483.3460, 285.8270, -2054.2910, 2827.7760, -1341.5370, 208.9520],
            [-3449.8890, -1158.3820, 8746.5230, -11485.6320, 5303.6090, -812.9390],
            [2200.0400, 2427.7190, -13651.1050, 16755.5240, -7510.4940, 1132.7380],
            [-696.2710, -1841.4000, 8624.9700, -10051.5300, 4400.0670, -655.0200],
            [88.2830, 444.5170, -1863.8640, 2095.2880, -901.7880, 132.9850],
        ]
    )
    expected = hminus.k_ff_coeff(wavelength, 2500.0, c_3a)
    np.testing.assert_allclose(hminus.k_ff(wavelength, 2500.0), expected, rtol=1e-12)
