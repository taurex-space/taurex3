"""Tests for default fitting bounds."""

import numpy as np

from taurex.data.spectrum import OffsetSpectra
from taurex.temperature import Guillot2010
from taurex.temperature import Rodgers2000


def test_default_fit_bounds_are_physical(tmp_path):
    """Default bounds for EScale, T_int_guillot, and Rodgers T_n are valid."""
    spec_file = tmp_path / "spec.dat"
    np.savetxt(
        spec_file,
        np.column_stack([np.linspace(3.0, 4.0, 9), np.full(9, 0.01), np.full(9, 1e-5)]),
    )
    escale_bounds = OffsetSpectra([str(spec_file)]).fitting_parameters()["EScale_1"][-1]
    assert escale_bounds[0] > 0.0
    assert escale_bounds[0] < 1.0 < escale_bounds[1]

    tint_bounds = Guillot2010().fitting_parameters()["T_int_guillot"][-1]
    assert tint_bounds == [0.0, 1000.0]

    rodgers_bounds = Rodgers2000([1000.0, 900.0]).fitting_parameters()["T_1"][-1]
    assert rodgers_bounds[0] < rodgers_bounds[1]
    assert rodgers_bounds == [300, 2500]
