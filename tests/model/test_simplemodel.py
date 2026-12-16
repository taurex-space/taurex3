"""Tests for the one-dimensional forward model."""

from unittest.mock import Mock

import astropy.units as u
import numpy as np
import pytest

from taurex.model.simplemodel import OneDForwardModel
from taurex.types import get_float_dtype


@pytest.fixture
def model():
    """Create a minimal model for testing native-grid normalization."""
    instance = object.__new__(OneDForwardModel)
    instance._native_grid = None
    return instance


def test_set_native_grid_accepts_plain_array(model):
    """Plain arrays remain supported and are stored sorted as floats."""
    model.set_native_grid(np.array([3, 1, 2]))

    np.testing.assert_array_equal(model.nativeWavenumberGrid, [1.0, 2.0, 3.0])
    assert model.nativeWavenumberGrid.dtype == get_float_dtype()


def test_set_native_grid_accepts_wavenumber_quantity(model):
    """Wavenumber quantities are normalized to the internal unit."""
    grid = np.array([3.0, 1.0, 2.0]) * u.k

    model.set_native_grid(grid)

    np.testing.assert_allclose(model.nativeWavenumberGrid, [1.0, 2.0, 3.0])


def test_set_native_grid_converts_wavelength_quantity(model):
    """Wavelength quantities are converted using spectral equivalencies."""
    grid = np.array([1.0, 2.0, 3.0]) * u.micron

    model.set_native_grid(grid)

    expected = np.sort(grid.to(u.k, equivalencies=u.spectral()).value)
    np.testing.assert_allclose(model.nativeWavenumberGrid, expected)


def test_set_native_grid_rejects_incompatible_quantity(model):
    """Quantities that are not spectral coordinates are rejected."""
    with pytest.raises(u.UnitConversionError):
        model.set_native_grid(np.array([1.0, 2.0, 3.0]) * u.kg)


def test_normalize_model_wngrid_converts_wavelength_quantity(model):
    """Public model grids are normalized to inverse centimetres."""
    normalized = model._normalize_wngrid(np.array([1.0, 2.0]) * u.micron)

    np.testing.assert_allclose(normalized, [10000.0, 5000.0])
    assert normalized.dtype == get_float_dtype()
    assert not isinstance(normalized, u.Quantity)


def test_normalize_model_wngrid_preserves_none(model):
    """An omitted model grid continues to select the native grid."""
    assert model._normalize_wngrid(None) is None


@pytest.mark.parametrize("on_demand", [False, True])
def test_model_prepares_contributions_for_external_path_integrals(on_demand):
    """External models can consume prepared contributions in path_integral."""
    wngrid = np.array([1000.0, 1001.0])
    contribution = Mock()
    model = Mock(
        built=True,
        nativeWavenumberGrid=wngrid,
        contribution_list=[contribution],
        _prepare_contributions_on_demand=on_demand,
    )
    model._normalize_wngrid.return_value = None

    def path_integral(grid, return_contrib):
        assert contribution.prepare.called is (not on_demand)
        if not on_demand:
            contribution.prepare.assert_called_once_with(model, grid)
        return wngrid, wngrid

    model.path_integral.side_effect = path_integral
    OneDForwardModel.model(model)
