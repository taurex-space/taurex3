"""Tests for HDF5 round-trip saving and loading of temperature and pressure profiles."""

import h5py
import numpy as np

from taurex.output.hdf5 import HDF5Output
from taurex.pressure import ArrayPressureProfile
from taurex.temperature import Guillot2010
from taurex.temperature import TemperatureArray
from taurex.util.hdf5 import load_pressure_from_hdf5
from taurex.util.hdf5 import load_temperature_from_hdf5


def test_guillot_hdf5_roundtrip_preserves_t_int(tmp_path):
    """Guillot2010 preserves T_int across HDF5 write and load."""
    profile = Guillot2010(T_irr=1200.0, T_int=600.0)
    path = tmp_path / "guillot.h5"
    with HDF5Output(str(path)) as out:
        grp = out.create_group("ModelParameters")
        profile.write(grp)
    with h5py.File(path, "r") as f:
        loaded = load_temperature_from_hdf5(f["ModelParameters"])
    assert loaded.internalTemperature == 600.0


def test_temperature_array_hdf5_roundtrip_preserves_pressures(tmp_path):
    """Reloading TemperatureArray preserves p_points across HDF5 write and load."""
    profile = TemperatureArray(tp_array=[1500.0, 900.0], p_points=[1e5, 1e1])
    pressures = np.logspace(6, 0, 10)
    profile.initialize_profile(nlayers=10, pressure_profile=pressures)
    path = tmp_path / "temparray.h5"
    with HDF5Output(str(path)) as out:
        grp = out.create_group("ModelParameters")
        profile.write(grp)
    with h5py.File(path, "r") as f:
        loaded = load_temperature_from_hdf5(f["ModelParameters"])
    loaded.initialize_profile(nlayers=10, pressure_profile=pressures)
    np.testing.assert_allclose(loaded.profile, profile.profile)


def test_array_pressure_hdf5_roundtrip(tmp_path):
    """Reloading ArrayPressureProfile keeps the same pressures and is_central flag."""
    levels = np.logspace(6, 0, 11)
    profile = ArrayPressureProfile(levels, is_central=False)
    profile.compute_pressure_profile()
    path = tmp_path / "pressure.h5"
    with HDF5Output(str(path)) as out:
        grp = out.create_group("ModelParameters")
        profile.write(grp)
    with h5py.File(path, "r") as f:
        loaded = load_pressure_from_hdf5(f["ModelParameters"])
    loaded.compute_pressure_profile()
    assert not loaded.is_central
    assert loaded.nLayers == profile.nLayers
    np.testing.assert_allclose(loaded.profile, profile.profile)
