"""The numpy fallback used if numba is not installed."""

import numpy as np

from taurex.model import emission


def test_numpy_fallback_keeps_quadrature_axis():
    """Numpy and explicit-loop versions agree."""
    rng = np.random.default_rng(0)
    args = (1, 4, 0, rng.random((4, 5, 3)), rng.random(4), rng.random(4), None)
    args += (5, 0, 3)
    np.testing.assert_allclose(
        emission.contribute_ktau_emission_numpy(*args),
        emission.contribute_ktau_emission_numba(*args),
    )
