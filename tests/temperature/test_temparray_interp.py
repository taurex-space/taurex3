"""Orientation of interpolated temperature arrays."""

import numpy as np

from taurex.temperature import TemperatureArray


def test_interpolated_array_keeps_surface_first():
    """Index 0 is the surface, also when the array is resampled."""
    profile = TemperatureArray(tp_array=[2000.0, 1000.0])
    profile.initialize_profile(nlayers=5)
    np.testing.assert_allclose(profile.profile, [2000, 1750, 1500, 1250, 1000])
