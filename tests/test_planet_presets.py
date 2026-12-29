"""Tests for the predefined planets."""

import pytest

from taurex.data.planet import Earth
from taurex.data.planet import Mars


@pytest.mark.parametrize("planet,gravity", [(Earth, 9.82), (Mars, 3.71)])
def test_surface_gravity(planet, gravity):
    """Presets reproduce the known surface gravity."""
    assert planet().gravity == pytest.approx(gravity, rel=0.01)
