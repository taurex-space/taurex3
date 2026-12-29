"""Regression tests."""

import numpy as np

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from taurex.chemistry import ConstantGas
from taurex.chemistry import TaurexChemistry
from taurex.contributions import AbsorptionContribution
from taurex.model import TransmissionModel
from taurex.opacity.interpolateopacity import InterpolatingOpacity
from taurex.opacity.ktables import KTable
from taurex.temperature import NPoint


class SyntheticOpacity(InterpolatingOpacity):
    """Smooth synthetic cross-section in cm2."""

    def __init__(self, name="H2O", wngrid=None):
        """Initialise."""
        super().__init__("synthetic", "linear")
        self.moleculeName = name
        if wngrid is None:
            wngrid = np.linspace(1000.0, 10000.0, 200)
        self.wavenumberGrid = wngrid
        self.temperatureGrid = np.array([100.0, 1000.0, 3000.0])
        self.pressureGrid = np.array([1e-1, 1e3, 1e7])
        line = 1e-22 * np.exp(-0.5 * ((wngrid - 5000.0) / 800.0) ** 2) + 1e-26
        self.xsecGrid = np.broadcast_to(line, (3, 3, line.size)).copy()

    moleculeName = None  # noqa: N815
    wavenumberGrid = None  # noqa: N815
    temperatureGrid = None  # noqa: N815
    pressureGrid = None  # noqa: N815
    xsecGrid = None  # noqa: N815


def make_model(klass, contributions, *opacities, **gases):
    """Build a model using synthetic opacities."""
    # other tests may leave the k-table mode switched on
    GlobalCache()["opacity_method"] = None
    cache = OpacityCache()
    cache.clear_cache()
    for opacity in opacities or (SyntheticOpacity(),):
        cache.add_opacity(opacity)
    chemistry = TaurexChemistry()
    # do not depend on opacities found on this machine or left by other tests
    chemistry._avail_active = list(cache.opacity_dict)
    for gas, mix in (gases or {"H2O": 1e-4}).items():
        chemistry.addGas(ConstantGas(gas, mix))
    model = klass(chemistry=chemistry, temperature_profile=NPoint(2000.0, 1000.0))
    for contribution in contributions:
        model.add_contribution(contribution)
    model.build()
    return model


def test_absorber_without_data_in_range():
    """A gas without opacity in the requested range contributes nothing."""
    water = SyntheticOpacity()
    sodium = SyntheticOpacity("Na", np.linspace(12000.0, 20000.0, 50))
    gases = {"H2O": 1e-4, "Na": 1e-6}
    both = make_model(
        TransmissionModel, [AbsorptionContribution()], water, sodium, **gases
    ).model()[1]
    only = make_model(TransmissionModel, [AbsorptionContribution()], water, **gases)
    np.testing.assert_allclose(both, only.model()[1])


class _SyntheticKTable(KTable, SyntheticOpacity):
    """K-table covering a given wavenumber grid."""

    weights = np.array([0.5, 0.5])

    def __init__(self, name="Na", wngrid=None):
        """Initialise."""
        SyntheticOpacity.__init__(self, name=name, wngrid=wngrid)
        self.xsecGrid = np.repeat(self.xsecGrid[..., None], 2, axis=-1)


def test_ktable_outside_range_returns_zeros():
    """A k-table outside the requested wavenumber range returns zeros."""
    ktab = _SyntheticKTable("Na", np.linspace(12000.0, 20000.0, 50))
    req = np.linspace(1000.0, 5000.0, 20)
    out = ktab.opacity(1000.0, 1e3, req)
    assert out.shape == (20, 2)
    np.testing.assert_array_equal(out, 0.0)
