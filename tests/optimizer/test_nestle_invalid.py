"""Nestle with invalid models and the requested method."""

from types import SimpleNamespace

import nestle
import numpy as np

from taurex.optimizer.nestle import NestleOptimizer


def test_nan_likelihood_and_method(monkeypatch):
    """Non-finite likelihoods must be replaceable and the method is passed on."""
    seen = {}

    def fake_sample(loglike, prior, ndim, **kwargs):
        seen.update(kwargs, value=loglike(np.zeros(ndim)))
        raise StopIteration

    monkeypatch.setattr(nestle, "sample", fake_sample)
    optimizer = NestleOptimizer(method="single")
    monkeypatch.setattr(optimizer, "log_likelihood", lambda theta: np.nan)
    try:
        optimizer.compute_fit()
    except StopIteration:
        pass
    assert seen["method"] == "single"
    assert np.isfinite(seen["value"])


def test_nestle_solution_map_and_scalar_sigma(monkeypatch):
    """MAP comes from the highest log-likelihood sample and sigma is scalar."""
    optimizer = NestleOptimizer()
    monkeypatch.setattr(
        type(optimizer), "fit_names", property(lambda self: ["p0", "p1"])
    )
    samples = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    weights = np.array([0.1, 0.8, 0.1])
    logl = np.array([-5.0, -2.0, -0.5])
    result = SimpleNamespace(
        logz=-1.0, logzerr=0.1, h=1.0, samples=samples, weights=weights, logl=logl
    )
    out = optimizer.store_nestle_output(result)
    fitparams = out["solution"]["fitparams"]
    cov = out["solution"]["covariance"]
    assert fitparams["p0"]["map"] == 3.0
    assert fitparams["p1"]["map"] == 30.0
    assert np.ndim(fitparams["p0"]["sigma"]) == 0
    assert fitparams["p0"]["sigma"] == np.sqrt(cov[0, 0])
    assert fitparams["p1"]["sigma"] == np.sqrt(cov[1, 1])
