"""Tests for file based instruments."""

import numpy as np

from taurex.instruments import InstrumentFile


def test_two_column_file(tmp_path):
    """Widths are derived from the grid if the file has none."""
    path = tmp_path / "noise.dat"
    np.savetxt(path, np.column_stack([np.linspace(1, 2, 11), np.full(11, 1e-5)]))
    np.testing.assert_allclose(InstrumentFile(path)._wlwidths, 0.1)
