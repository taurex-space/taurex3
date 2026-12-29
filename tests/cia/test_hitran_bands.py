"""HITRAN CIA files whose band limits depend on temperature."""

import numpy as np

from taurex.cia import HitranCIA


def test_band_limits_change_with_temperature(tmp_path):
    """The tabulated values must be recovered at and between temperatures."""
    path = tmp_path / "N2-N2_test.cia"
    with open(path, "w") as f:
        for temp, stop, value in ((200, 450, 1e-44), (210, 550, 2e-44)):
            wn = np.arange(0.0, stop + 1.0)
            f.write(f"N2-N2 0.000 {stop}.000 {wn.size} {temp}.0 {value} 0.0 x 1\n")
            f.writelines(f"{w:.4f} {value:.4E}\n" for w in wn)
    cia = HitranCIA(str(path))
    assert np.all(np.diff(cia.wavenumberGrid) > 0)
    wn = np.array([50.0, 100.5, 300.0])
    np.testing.assert_allclose(cia.cia(200.0, wn), 1e-54)
    np.testing.assert_allclose(cia.cia(205.0, wn), 1.5e-54)
    np.testing.assert_allclose(cia.cia(210.0, wn), 2e-54)
