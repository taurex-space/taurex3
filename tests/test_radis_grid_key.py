"""Tests for the RADIS wavenumber grid setting in OpacityCache."""

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache


def test_set_radis_wavenumber_sets_radis_grid():
    """set_radis_wavenumber stores the grid under the radis_grid key."""
    gcache = GlobalCache()
    old_radis = gcache["radis_grid"]
    old_radius = gcache["radius_grid"]
    try:
        gcache["radis_grid"] = None
        gcache["radius_grid"] = None
        OpacityCache().set_radis_wavenumber(1000, 2000, 500)
        assert gcache["radis_grid"] == (1000, 2000, 500)
        assert gcache["radius_grid"] is None
    finally:
        gcache["radis_grid"] = old_radis
        gcache["radius_grid"] = old_radius
