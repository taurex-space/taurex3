"""Regression test for the standalone joint retrieval example."""

import json
import os
import pickle  # noqa: S403
import subprocess  # noqa: S404
import sys
from pathlib import Path

import numpy as np
import pytest

from examples.library import joint_retrieval


class SyntheticModel:
    """Provide a linear spectrum with a known temperature sensitivity."""

    fittingParameters = {"T": None}

    def __init__(self, grid, slope):
        """Store the expected observation grid and linear response."""
        self.grid = grid
        self.slope = slope

    def build(self):
        """Provide the model build hook used by the example."""

    def __setitem__(self, parameter, temperature):
        """Set the shared temperature for the next model evaluation."""
        assert parameter == "T"
        self.temperature = temperature

    def model(self, wngrid):
        """Return a constant spectrum on this observation's grid."""
        np.testing.assert_array_equal(wngrid, self.grid)
        flux = np.full(self.grid.shape, self.slope * self.temperature)
        return self.grid, flux, None, None


def test_joint_retrieval_on_distinct_observation_grids(tmp_path, monkeypatch, capsys):
    """Recover the analytic joint mean from two equally weighted spectra."""
    inputs = []
    centers = (1400.0, 1600.0)
    uncertainty = 2e-5
    temperature_sigma = 30.0
    for name, wavelengths, center in (
        ("transit", [1.4, 1.6, 1.8], centers[0]),
        ("eclipse", [2.4, 2.6, 2.8, 3.0], centers[1]),
    ):
        wavelengths = np.asarray(wavelengths)
        slope = uncertainty / (temperature_sigma * np.sqrt(wavelengths.size))
        data = np.column_stack(
            (
                wavelengths,
                np.full_like(wavelengths, slope * center),
                np.full_like(wavelengths, uncertainty),
            )
        )
        spectrum_path = tmp_path / f"{name}.dat"
        np.savetxt(spectrum_path, data)
        config_path = tmp_path / f"{name}.yaml"
        config_path.write_text(
            f"Observation:\n  observed_spectrum: {json.dumps(spectrum_path.as_posix())}\n",
            encoding="utf-8",
        )
        inputs.append(str(config_path))

    def generate_model(parser, obs):
        slope = uncertainty / (temperature_sigma * np.sqrt(obs.spectrum.size))
        return SyntheticModel(obs.wavenumberGrid, slope)

    sample = joint_retrieval.nestle.sample

    def check_likelihood_then_sample(log_likelihood, prior, **kwargs):
        # Check both Gaussian terms, including their normalization. Unequal
        # dataset sizes and different centers expose reuse or omission of a term.
        normalization = -7 * np.log(uncertainty * np.sqrt(2 * np.pi))
        for temperature in (1400.0, 1500.0, 1600.0):
            penalty = sum(((temperature - c) / temperature_sigma) ** 2 for c in centers)
            assert log_likelihood([temperature]) == pytest.approx(
                normalization - 0.5 * penalty, abs=1e-10
            )
        return sample(log_likelihood, prior, **kwargs)

    monkeypatch.setattr(
        joint_retrieval.ParameterParser, "setup_globals", lambda _: None
    )
    monkeypatch.setattr(
        joint_retrieval.ParameterParser, "generate_appropriate_model", generate_model
    )
    monkeypatch.setattr(joint_retrieval.nestle, "sample", check_likelihood_then_sample)
    monkeypatch.setattr(
        sys, "argv", ["joint_retrieval.py", *inputs, "T", "1300", "1700"]
    )

    joint_retrieval.main()

    mean = float(capsys.readouterr().out.strip().removeprefix("Posterior mean of T: "))
    # Allow sampling error below one quarter of the joint posterior width.
    assert mean == pytest.approx(1500, abs=5)


def test_joint_retrieval_with_example_configurations(tmp_path):
    """Run the CLI with both shipped YAML files and local synthetic data."""
    root = Path(__file__).resolve().parents[2]
    script = root / "examples/library/joint_retrieval.py"
    configs = script.with_suffix("")

    opacity_dir = tmp_path / "opacities"
    opacity_dir.mkdir()
    temperatures = np.array([1000.0, 2000.0])
    pressures = np.logspace(-5, 6, 12)
    wavenumbers = np.linspace(3000, 8000, 101)
    with (opacity_dir / "H2O_test.pickle").open("wb") as stream:
        pickle.dump(
            {
                "t": temperatures,
                "p": pressures,
                "wno": wavenumbers,
                "xsecarr": np.full(
                    (pressures.size, temperatures.size, wavenumbers.size), 1e-23
                ),
            },
            stream,
        )

    for geometry, wavelengths in (
        ("transmission", [1.4, 1.6, 1.8]),
        ("emission", [2.4, 2.6, 2.8, 3.0]),
    ):
        np.savetxt(
            tmp_path / f"{geometry}.dat",
            np.column_stack(
                (wavelengths, np.zeros(len(wavelengths)), np.ones(len(wavelengths)))
            ),
        )

    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(script),
            str(configs / "transmission.yaml"),
            str(configs / "emission.yaml"),
            "T",
            "1300",
            "1700",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    prefix = "Posterior mean of T: "
    (summary,) = (
        line for line in result.stdout.splitlines() if line.startswith(prefix)
    )
    posterior = float(summary.removeprefix(prefix))
    assert 1300 < posterior < 1700
