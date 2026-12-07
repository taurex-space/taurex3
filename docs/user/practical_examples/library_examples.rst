Library Examples
================

These scripts show how to use and extend TauREx from Python. They are
included in the source checkout under ``examples/library/``.

- :download:`Joint transit and eclipse retrieval <../../../examples/library/joint_retrieval.py>`
  fits one shared parameter to two spectra using separate TauREx YAML
  configurations and observation grids.
- :download:`Randomized chemistry <../../../examples/library/chemistry_randomizer.py>`
  uses a TauREx configuration to generate spectra for randomized chemical
  abundances. It comes with a
  :download:`sample parameter file <../../../examples/library/chemistry_randomizer.par>`.
- :download:`Custom chemistry profile <../../../examples/library/example_chem.py>`
  demonstrates how to expose a fitting parameter for each molecule.
- :download:`Custom instrument <../../../examples/library/example_inst.py>`
  bins a model spectrum onto a WFC3 wavelength grid and assigns Gaussian
  noise uncertainties.
- :download:`Custom temperature profile <../../../examples/library/example_temp.py>`
  demonstrates how to expose fitting parameters for a temperature profile.
