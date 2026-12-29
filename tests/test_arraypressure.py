"""Pressure arrays given as layer boundaries."""

import numpy as np

from taurex.pressure import ArrayPressureProfile


def test_boundaries_are_stable():
    """N+1 boundaries give N layers, however often they are computed."""
    levels = np.logspace(6, 0, 11)
    profile = ArrayPressureProfile(levels, is_central=False)
    for _ in range(3):
        profile.compute_pressure_profile()
        assert profile.nLayers == profile.profile.size == 10
        np.testing.assert_allclose(profile.pressure_profile_levels, levels)
