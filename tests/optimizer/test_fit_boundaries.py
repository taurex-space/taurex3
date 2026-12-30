"""Regression tests."""

import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from taurex.chemistry import ConstantGas
from taurex.chemistry import TaurexChemistry
from taurex.contributions import AbsorptionContribution
from taurex.core.priors import Gaussian
from taurex.data.spectrum import ArraySpectrum
from taurex.model import TransmissionModel
from taurex.opacity.interpolateopacity import InterpolatingOpacity
from taurex.optimizer.nestle import NestleOptimizer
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


def test_fit_boundaries():
    """Boundaries are given in the fitting space."""
    model = make_model(TransmissionModel, [AbsorptionContribution()])
    model.model()
    optimizer = NestleOptimizer(model=model)
    optimizer.enable_fit("T_surface")
    optimizer.enable_fit("H2O")
    assert (-12.0, -1.0) in [tuple(b) for b in optimizer.fit_boundaries]


def _install_stub_polychord(monkeypatch):
    """Install minimal stub modules for pypolychord and dyPolyChord."""
    recorded = {}

    fake_pc = types.ModuleType("pypolychord")
    fake_pc_priors = types.ModuleType("pypolychord.priors")
    fake_pc_settings = types.ModuleType("pypolychord.settings")
    fake_pc_priors.UniformPrior = object
    fake_pc_settings.PolyChordSettings = lambda ndim, nderived: SimpleNamespace(
        ndim=ndim, nderived=nderived
    )

    def fake_run_polychord(loglike, ndim, nderived, settings, prior):
        recorded["settings"] = settings
        recorded["prior_mid"] = prior([0.5] * ndim)

    fake_pc.run_polychord = fake_run_polychord

    fake_dypc = types.ModuleType("dyPolyChord")
    fake_dypc_utils = types.ModuleType("dyPolyChord.pypolychord_utils")

    def fake_run_dypolychord(my_callable, *args, **kwargs):
        recorded["dy_prior_mid"] = my_callable.prior([0.5] * my_callable.ndim)

    fake_dypc_utils.RunPyPolyChord = lambda likelihood, prior, ndim: SimpleNamespace(
        likelihood=likelihood, prior=prior, ndim=ndim
    )
    fake_dypc.pypolychord_utils = fake_dypc_utils
    fake_dypc.run_dypolychord = fake_run_dypolychord

    for name, mod in (
        ("pypolychord", fake_pc),
        ("pypolychord.priors", fake_pc_priors),
        ("pypolychord.settings", fake_pc_settings),
        ("dyPolyChord", fake_dypc),
        ("dyPolyChord.pypolychord_utils", fake_dypc_utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return recorded


def _write_fake_polychord_output(out_dir):
    """Write minimal 1-.txt and 1-.stats files matching PolyChord layout."""
    chain = np.array(
        [
            [0.4, 2.0, 1400.0, 0.0],
            [0.6, 1.0, 1500.0, 0.0],
        ]
    )
    np.savetxt(out_dir / "1-.txt", chain)
    stats_lines = [f"header {i}\n" for i in range(8)]
    stats_lines.append("log(Z) = -10.0 +/- 0.1\n")
    stats_lines.extend([f"sep {i}\n" for i in range(5)])
    stats_lines.append("1  0.0  0.0  -10.0  +/-  0.1\n")
    (out_dir / "1-.stats").write_text("".join(stats_lines))


def test_polychord_nlive_and_no_clustering_stubbed(tmp_path, monkeypatch):
    """The PolyChord wrapper honors num_live_points and reads 1-.txt without clustering."""
    recorded = _install_stub_polychord(monkeypatch)
    sys.modules.pop("taurex.optimizer.polychord", None)
    pc_mod = importlib.import_module("taurex.optimizer.polychord")

    _write_fake_polychord_output(tmp_path)
    model = make_model(TransmissionModel, [AbsorptionContribution()])
    model.model()
    obs = ArraySpectrum(np.array([[2.0, 0.01, 1e-4], [3.0, 0.01, 1e-4]]))
    opt = pc_mod.PolyChordOptimizer(
        polychord_path=str(tmp_path),
        observed=obs,
        model=model,
        num_live_points=42,
        cluster=False,
    )
    opt.enable_fit("T_surface")
    opt.compute_fit()

    assert recorded["settings"].nlive == 42
    params = opt._polychord_output["solutions"]["solution0"]["fit_params"]
    assert "T_surface" in params
    assert float(params["T_surface"]["nest_map"].ravel()[0]) == 1500.0


def test_dypolychord_uses_fitting_priors_stubbed(tmp_path, monkeypatch):
    """The dyPolyChord wrapper samples through fitting_priors instead of fit_boundaries."""
    recorded = _install_stub_polychord(monkeypatch)
    sys.modules.pop("taurex.optimizer.polychord", None)
    sys.modules.pop("taurex.optimizer.dypolychord", None)
    dypc_mod = importlib.import_module("taurex.optimizer.dypolychord")
    monkeypatch.setattr(dypc_mod.time, "sleep", lambda _s: None)

    _write_fake_polychord_output(tmp_path)
    model = make_model(TransmissionModel, [AbsorptionContribution()])
    model.model()
    obs = ArraySpectrum(np.array([[2.0, 0.01, 1e-4], [3.0, 0.01, 1e-4]]))
    opt = dypc_mod.DyPolyChordOptimizer(
        polychord_path=str(tmp_path),
        observed=obs,
        model=model,
        cluster=False,
    )
    opt.enable_fit("T_surface")
    opt.set_prior("T_surface", Gaussian(mean=1234.0, std=50.0))
    opt.compute_fit()

    np.testing.assert_allclose(recorded["dy_prior_mid"], [1234.0])
