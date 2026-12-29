"""Regression tests."""

import numpy as np

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from taurex.chemistry import ConstantGas
from taurex.chemistry import TaurexChemistry
from taurex.contributions import AbsorptionContribution
from taurex.contributions import SimpleCloudsContribution
from taurex.model import DirectImageModel
from taurex.model import EmissionModel
from taurex.opacity.interpolateopacity import InterpolatingOpacity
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


def test_deep_cloud_keeps_emission():
    """A cloud deck below the photosphere must not remove the planet flux."""
    clear = make_model(EmissionModel, [AbsorptionContribution()]).model()[1]
    cloudy = make_model(
        EmissionModel, [AbsorptionContribution(), SimpleCloudsContribution(8e5)]
    ).model()[1]
    np.testing.assert_allclose(cloudy, clear, rtol=1e-2)


def test_high_cloud_emits_as_blackbody_at_cloud_top():
    """A high deck radiates at the temperature of its top layer."""
    model = make_model(EmissionModel, [SimpleCloudsContribution(1e3)])
    grid, flux = model.model()[:2]
    top = np.where(model.pressureProfile >= 1e3)[0][-1]
    from taurex.util.emission import black_body

    expected = (
        black_body(grid, model.temperatureProfile[top])
        / black_body(grid, model.star.temperature)
        * (model.planet.get_planet_radius("m") / model.star.radius) ** 2
    )
    np.testing.assert_allclose(flux, expected, rtol=1e-6)


def test_direct_image_with_cloud_deck_is_nonzero():
    """Direct imaging with a cloud deck retains non-zero thermal flux."""
    cloudy = make_model(
        DirectImageModel, [AbsorptionContribution(), SimpleCloudsContribution(1e4)]
    ).model()[1]
    assert np.all(cloudy > 0.0)
