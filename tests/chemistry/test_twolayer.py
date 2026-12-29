"""Tests for the two-layer gas."""

import numpy as np
import pytest

from taurex.chemistry import TwoLayerGas


@pytest.mark.parametrize("nlayers", [5, 10, 25, 45, 50, 65, 100])
def test_any_number_of_layers(nlayers):
    """Smoothing works for every number of layers."""
    gas = TwoLayerGas("CH4", 1e-4, 1e-8)
    gas.initialize_profile(nlayers, None, np.logspace(6, -1, nlayers))
    assert gas.mixProfile.size == nlayers
    assert gas.mixProfile[0] == pytest.approx(1e-4)
    assert gas.mixProfile[-1] == pytest.approx(1e-8)


def test_transition_pressure_default_bounds_are_in_pascal():
    """Default bounds for <mol>_P cover atmospheric pressures in Pa."""
    gas = TwoLayerGas("CH4", 1e-4, 1e-8)
    bounds = gas.fitting_parameters()["CH4_P"][-1]
    assert bounds == [1.0, 1e5]
