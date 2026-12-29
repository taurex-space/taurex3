"""Several opacity folders."""

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from taurex.cache.ktablecache import KTableCache


def test_list_of_paths(tmp_path):
    """Opacities and k-tables are searched in every folder of a list."""
    folders = [tmp_path / "a", tmp_path / "b"]
    for folder, molecule in zip(folders, ("H2O", "CH4"), strict=True):
        folder.mkdir()
        (folder / f"{molecule}.pickle").touch()
    previous_xsec = GlobalCache()["xsec_path"]
    previous_ktab = GlobalCache()["ktable_path"]
    try:
        OpacityCache().set_opacity_path([str(folder) for folder in folders])
        assert {"H2O", "CH4"} <= OpacityCache().find_list_of_molecules()
        KTableCache().set_ktable_path([str(folder) for folder in folders])
        assert {"H2O", "CH4"} <= KTableCache().find_list_of_molecules()
    finally:
        GlobalCache()["xsec_path"] = previous_xsec
        GlobalCache()["ktable_path"] = previous_ktab
