"""Tests for CIA cache recovery after a failed lookup."""

from taurex.cache import CIACache


def test_ciacache_recovers_after_failed_lookup(tmp_path):
    """Setting a valid CIA path after a failed lookup allows loading."""
    cache = CIACache()
    old_path = cache._cia_path
    old_dict = cache.cia_dict
    try:
        cache.cia_dict = {}
        cache._cia_path = None
        if hasattr(cache, "_done"):
            cache._done = False

        try:
            _ = cache["H2-H2"]
        except Exception:  # noqa: S110
            pass

        cia_file = tmp_path / "H2-H2_2011.cia"
        with open(cia_file, "w") as f:
            for temp in (200.0, 1000.0):
                f.write(
                    f"H2-H2 20.0 10000.0 2 {temp:.1f} 1e-44\n"
                    "20.0 1e-45\n"
                    "10000.0 1e-45\n"
                )
        cache.set_cia_path(str(tmp_path))
        assert cache["H2-H2"].pairName == "H2-H2"
    finally:
        cache.cia_dict = old_dict
        cache._cia_path = old_path
        if hasattr(cache, "_done"):
            cache._done = False
