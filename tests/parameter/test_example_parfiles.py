"""Tests that shipped example parameter files parse cleanly."""

from pathlib import Path

import pytest

from taurex.parameter import ParameterParser


PARFILES_DIR = Path(__file__).resolve().parents[2] / "examples" / "parfiles"


@pytest.mark.parametrize(
    "filename,expected_class",
    [
        ("multinest.par", "Guillot2010"),
        ("transmission_model.par", "NPoint"),
        ("transmission_equil.par", "NPoint"),
    ],
)
def test_example_parfiles_temperature_profile(filename, expected_class):
    """Shipped example parfiles build their temperature profiles cleanly."""
    parser = ParameterParser()
    parser.read(str(PARFILES_DIR / filename))
    profile = parser.generate_temperature_profile()
    assert type(profile).__name__ == expected_class
