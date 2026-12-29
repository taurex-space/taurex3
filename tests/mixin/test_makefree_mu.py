"""Mean molecular weight of MakeFree chemistries."""

import numpy as np

from taurex.chemistry import ConstantGas
from taurex.data.profiles.chemistry.filechemistry import ChemistryFile
from taurex.mixin import enhance_class
from taurex.mixin.mixins import MakeFreeMixin
from taurex.util import get_molecular_weight


def test_mu_matches_normalised_mixture(tmp_path):
    """Mu is the abundance weighted mass of the final mixture."""
    path = tmp_path / "chem.dat"
    np.savetxt(path, np.tile([0.85, 0.15], (5, 1)))
    chem = enhance_class(
        ChemistryFile, MakeFreeMixin, gases=["H2", "He"], filename=str(path)
    )
    chem.addGas(ConstantGas("H2O", 0.1))
    chem.initialize_chemistry(5, np.full(5, 1000.0), np.logspace(6, 0, 5))
    gases = list(chem.activeGases) + list(chem.inactiveGases)
    expected = sum(get_molecular_weight(g) * chem.get_gas_mix_profile(g) for g in gases)
    np.testing.assert_allclose(chem.muProfile, expected)
