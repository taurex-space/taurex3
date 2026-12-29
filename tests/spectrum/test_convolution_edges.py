"""Model coverage needed by the convolving binner."""

import numpy as np

from taurex.data.spectrum import OffsetSpectraCont
from taurex.optimizer.nestle import NestleOptimizer
from taurex.util import clip_native_to_wngrid


def test_flat_spectrum_stays_flat_at_the_edges(tmp_path):
    """The clipped model must cover the convolution kernel of the edge bins."""
    wl = np.linspace(3.0, 4.5, 300)
    np.savetxt(
        tmp_path / "s.dat",
        np.column_stack([wl, np.full(300, 0.01), np.full(300, 1e-5)]),
    )
    np.savetxt(
        tmp_path / "r.dat", np.column_stack([np.linspace(1, 6, 9), np.full(9, 100.0)])
    )
    obs = OffsetSpectraCont(
        [str(tmp_path / "s.dat")], path_broadening=[str(tmp_path / "r.dat")]
    )
    binner = obs.create_binner()
    native = np.sort(10000.0 / np.linspace(1.0, 6.0, 40000))
    clipped = clip_native_to_wngrid(native, binner.model_wngrid)
    binned = binner.bindown(clipped, np.full(clipped.size, 0.01))[1]
    np.testing.assert_allclose(binned, 0.01, rtol=1e-6)

    class _FlatModel:
        fittingParameters = {}
        derivedParameters = {}

        def model(self, wngrid=None):
            grid = clip_native_to_wngrid(native, wngrid)
            return grid, np.full(grid.size, 0.01), None, None

    opt = NestleOptimizer(observed=obs, model=_FlatModel())
    chi2 = opt.chisq_trans(np.array([]), obs.spectrum, obs.errorBar)
    # A flat 0.01 model matching a flat 0.01 spectrum gives residuals near zero
    # (chisq_trans turns exact 0.0 into nan; edge clipping would give > 1e6).
    assert np.isnan(chi2) or chi2 < 1e-6
