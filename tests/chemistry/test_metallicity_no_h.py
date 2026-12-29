"""Tests for metallicity calculation without H or He."""

import numpy as np
import pytest

from taurex.chemistry import ConstantGas
from taurex.chemistry import TaurexChemistry


def test_metallicity_without_hydrogen_or_helium():
    """Atmospheres without H or He return finite metallicity without KeyError."""
    chem = TaurexChemistry(fill_gases="CO2")
    chem.addGas(ConstantGas("N2", 1e-3))
    chem.initialize_chemistry(5, np.full(5, 1000.0), np.logspace(6, 0, 5))
    # Z = 1 - X - Y = 1.0; metallicity = Z / Z_solar (Z_solar = 0.013)
    assert chem.metallicity == pytest.approx(1.0 / 0.013)
