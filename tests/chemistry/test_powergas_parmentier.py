"""Physical check of the tabulated power-law coefficients."""

import h5py
import numpy as np

from taurex.chemistry import PowerGas
from taurex.output.hdf5 import HDF5Output
from taurex.util.hdf5 import load_gas_from_hdf5


def test_water_not_dissociated_at_1500_kelvin():
    """Parmentier et al. (2018): water keeps its deep abundance at 1500 K."""
    gas = PowerGas("H2O")
    pressure = np.logspace(6, 2, 5)
    gas.initialize_profile(5, np.full(5, 1500.0), pressure)
    np.testing.assert_allclose(gas.mixProfile, 10**-3.3, rtol=1e-3)


def test_powergas_default_coefficients_write_to_hdf5(tmp_path):
    """Writing a PowerGas with tabulated (None) coefficients succeeds."""
    gas = PowerGas("H2O")
    path = tmp_path / "powergas.h5"
    with HDF5Output(str(path)) as out:
        grp = out.create_group("Chem")
        gas.write(grp)
    with h5py.File(path, "r") as f:
        loaded = load_gas_from_hdf5(f["Chem"], "H2O")
    assert isinstance(loaded, PowerGas)
    assert loaded._profile_type == "H2O"
