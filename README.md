# Project structure

Numbered folders follow the actual order of investigation, not alphabetical. `_shared/`
holds library code (`binary_search_capacity.py`, `multi_activation.py`,
`power_family_sweep.py`) imported by scripts in the numbered folders — each of those
scripts adds `_shared` to its path automatically, so run them from inside their own
folder (e.g. `cd 02_capacity_vs_continuity_power_family && python power_family_binary.py`).

- **00_original_project** — the original source materials (unmodified): `neural.py`,
  `bifurcation.py`, the group presentation PDF.
- **01_mechanism_and_initialization** — the fixed initialization scheme and the
  neuron-as-basis-function / domain-ownership interpretability work.
- **02_capacity_vs_continuity_power_family** — the `x^n` / `x^(1/n)` study: bounded vs.
  unbounded derivative, plus the later slope-vs-curvature follow-up
  (`second_derivative_check.py`).
- **03_capacity_vs_extrema_chebyshev** — the equal-amplitude extrema-count study.
- **04_discontinuity_ramp_sweep** — ramp-width sweep bridging continuity into the true
  step function.
- **05_scale_width_height_sweep** — domain width / output height, naive vs. properly
  normalized.
- **06_generalization_and_overfitting** — random-noise negative control, train/test
  retroactive check, local-derivative diagnostic.
- **07_activation_functions** — sigmoid/tanh/ReLU calibration.
- **08_pytorch_validation** — informed init vs. PyTorch/Adam defaults.
- **09_logistic_map_classical_dynamics** — bifurcation point detection, bifurcation
  diagram, Lyapunov exponent, sensitive dependence, universality check (no neural
  network involved — pure dynamical-systems analysis).
- **10_logistic_map_function_approximator** — where the function approximator actually
  gets applied to the logistic map: the failed raw-orbit attempt (informative), fitting
  the Lyapunov exponent itself, and the autoregressive-divergence experiment.

Each numbered folder's `.py` files and the `.png` plots they produced are kept together.
