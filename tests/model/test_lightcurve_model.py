"""Tests for LightCurveModel limb-darkening loading and pylightcurve calls."""

import pickle  # noqa: S403
import sys
import types

import numpy as np
import pytest

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from taurex.chemistry import ConstantGas
from taurex.chemistry import TaurexChemistry
from taurex.contributions import AbsorptionContribution
from taurex.model import EmissionModel
from taurex.model import TransmissionModel
from taurex.model.lightcurve.lightcurve import LightCurveModel
from taurex.opacity.interpolateopacity import InterpolatingOpacity
from taurex.temperature import Isothermal


class _SyntheticOpacity(InterpolatingOpacity):
    """Smooth synthetic cross-section in cm2."""

    def __init__(self, name="H2O"):
        """Initialise."""
        super().__init__("synthetic", "linear")
        self.moleculeName = name
        wngrid = np.linspace(5000.0, 10000.0, 50)
        self.wavenumberGrid = wngrid
        self.temperatureGrid = np.array([100.0, 1500.0, 3000.0])
        self.pressureGrid = np.array([1e-1, 1e3, 1e7])
        line = np.full(wngrid.size, 1e-24)
        self.xsecGrid = np.broadcast_to(line, (3, 3, line.size)).copy()

    moleculeName = None  # noqa: N815
    wavenumberGrid = None  # noqa: N815
    temperatureGrid = None  # noqa: N815
    pressureGrid = None  # noqa: N815
    xsecGrid = None  # noqa: N815


def _make_forward_model(klass):
    """Build a minimal forward model with synthetic opacity."""
    GlobalCache()["opacity_method"] = None
    cache = OpacityCache()
    cache.clear_cache()
    cache.add_opacity(_SyntheticOpacity())
    chemistry = TaurexChemistry()
    chemistry._avail_active = list(cache.opacity_dict)
    chemistry.addGas(ConstantGas("H2O", 1e-4))
    model = klass(chemistry=chemistry, temperature_profile=Isothermal(1500.0))
    model.add_contribution(AbsorptionContribution())
    return model


def _write_lc_pickle(path, ld_cols=4):
    """Write a minimal light-curve pickle file for the wfc3 band."""
    n_bins = 2
    n_times = 5
    times = np.linspace(-0.05, 0.05, n_times)
    data = np.ones((n_bins, n_times, 2))
    data[:, :, 1] = 1e-4
    obs = np.array([[1.25, 0.01, 1e-4, 0.1], [1.55, 0.01, 1e-4, 0.1]])
    payload = {
        "orbital_info": {
            "mt": 0.0,
            "i": 89.0,
            "period": 3.0,
            "periastron": 0.0,
            "sma_over_rs": 8.0,
            "e": 0.0,
        },
        "obs_spectrum": obs,
        "wfc3": {
            "time_series": times,
            "data": data,
            "ld_coeff": np.full((n_bins, ld_cols), 0.1),
        },
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def test_load_ldcoeff_accepts_four_and_rejects_other(tmp_path):
    """Four-coefficient limb darkening loads while non-4 raises ValueError."""
    good = tmp_path / "good.pickle"
    _write_lc_pickle(good, ld_cols=4)
    lc = LightCurveModel(_make_forward_model(TransmissionModel), str(good), ["wfc3"])
    assert lc.ld_coeff_file.shape == (2, 4)

    bad = tmp_path / "bad.pickle"
    _write_lc_pickle(bad, ld_cols=2)
    with pytest.raises(ValueError, match="4 ldcoeff"):
        LightCurveModel(_make_forward_model(TransmissionModel), str(bad), ["wfc3"])


def test_light_curve_chain_calls_pylightcurve_v4_signatures(tmp_path, monkeypatch):
    """Transit uses method='claret' and eclipse passes Fp/Fs directly."""
    calls = {}
    fake_plc = types.ModuleType("pylightcurve")

    def fake_transit(ld, rp_rs, *args, method="claret", **kwargs):
        calls["transit"] = (ld, rp_rs, method, args)
        return np.ones_like(args[-1])

    def fake_eclipse(fp_fs, rp_rs, *args, **kwargs):
        calls["eclipse"] = (fp_fs, rp_rs, args)
        return np.ones_like(args[-1])

    fake_plc.transit = fake_transit
    fake_plc.eclipse = fake_eclipse
    monkeypatch.setitem(sys.modules, "pylightcurve", fake_plc)

    lc_file = tmp_path / "lc.pickle"
    _write_lc_pickle(lc_file)

    tm_lc = LightCurveModel(
        _make_forward_model(TransmissionModel), str(lc_file), ["wfc3"]
    )
    times = np.linspace(-0.05, 0.05, 5)
    tm_lc.light_curve_chain(
        np.array([0.01]),
        times,
        3.0,
        8.0,
        0.0,
        89.0,
        0.0,
        0.0,
        np.array([[0.1, 0.1, 0.1, 0.1]]),
        np.array([1.0]),
    )
    assert calls["transit"][1] == pytest.approx(0.1)
    assert calls["transit"][2] == "claret"

    em_lc = LightCurveModel(_make_forward_model(EmissionModel), str(lc_file), ["wfc3"])
    em_lc.light_curve_chain(
        np.array([0.0025]),
        times,
        3.0,
        8.0,
        0.0,
        89.0,
        0.0,
        0.0,
        np.array([[0.1, 0.1, 0.1, 0.1]]),
        np.array([1.0]),
    )
    assert calls["eclipse"][0] == pytest.approx(0.0025)


def test_light_curve_model_runs_with_pylightcurve(tmp_path):
    """End-to-end transit and eclipse light curves run with pylightcurve 4."""
    pytest.importorskip("pylightcurve")
    lc_file = tmp_path / "lc.pickle"
    _write_lc_pickle(lc_file)

    tm_lc = LightCurveModel(
        _make_forward_model(TransmissionModel), str(lc_file), ["wfc3"]
    )
    tm_lc.build()
    _, transit_flux, _, _ = tm_lc.model()
    assert transit_flux.shape == (10,)
    assert np.all(np.isfinite(transit_flux))
    assert transit_flux.min() < 1.0

    em_lc = LightCurveModel(_make_forward_model(EmissionModel), str(lc_file), ["wfc3"])
    em_lc.build()
    _, eclipse_flux, _, extra = em_lc.model()
    assert eclipse_flux.shape == (10,)
    assert np.all(np.isfinite(eclipse_flux))
    # Verify eclipse depth at mid_time=0.0 matches binned Fp/Fs (not sqrt(Fp/Fs))
    binned_fp_fs = extra[2]
    t_ecl = np.array([0.0, 0.5])
    lc_ecl = em_lc.light_curve_chain(
        binned_fp_fs[:1],
        t_ecl,
        3.0,
        8.0,
        0.0,
        89.0,
        0.0,
        0.0,
        np.array([[0.1, 0.1, 0.1, 0.1]]),
        np.array([1.0]),
    )
    depth = (lc_ecl[1] - lc_ecl[0]) / lc_ecl[1]
    expected_depth = binned_fp_fs[0] / (1.0 + binned_fp_fs[0])
    assert depth == pytest.approx(expected_depth, rel=1e-2)
