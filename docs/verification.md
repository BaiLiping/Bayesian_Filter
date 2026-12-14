# Numerical verification

[Quick start](../README.md) · [Models and units](models.md)

Run `python -m pytest -q` after installing the development dependencies.
The tests use deterministic seeds and need no external datasets.

| Check | Independent comparison |
| --- | --- |
| [Motion and sensors](../tests/test_models.py) | Finite differences, forward and inverse geometry, straight motion and the zero-turn limit |
| [Filters](../tests/test_filters.py) | Information-form Gaussian posterior, analytic quadratic moments, a Monte Carlo posterior and angle wrapping |
| [Invariant Kalman filter](../tests/test_invariant_kalman.py) | Matrix exponentials for pose and error propagation, a finite correction across ±π, and invariance under a change of map coordinates |
| [Score Kalman filter](../tests/test_score_kalman.py) | Kalman limit, analytic moments of quadratic drift, a nonlinear posterior by quadrature and the authors' reference equations |
| [Distributions](../tests/test_distributions.py) | Total covariance, mixture density, normalized log weights and resampling frequencies |
| [Association and metrics](../tests/test_association.py) | Enumeration on trees, clutter rescaling, Gaussian density and chi-square quantiles from SciPy, empty and unbalanced sets |
| [Runnable examples](../tests/test_examples.py) | Shared scans, whole-track errors, missing observations and competing assignments |

## Score Kalman reference

The [v2 companion](https://arxiv.org/src/2605.16644v2/anc/score-kalman-filter-companion.zip)
supplies the reference for the directional recovery test. For a scalar prior
with mean 0.3 and central moments of degrees 2–4 equal to 0.035, 0.00075 and
0.0032625, the test compares the cubic score coefficients, degree-five closure
and posterior moments against `skf/numerics.py`. The observation is 0.4 with
variance 0.1 and the likelihood is applied once.

The [package defaults](models.md#prediction-and-recovery) use additional
Stein tests and recenter every moment. The oscillator example uses an adaptive
integrator and a single oscillator. Its output illustrates the package API.
The paper's coupled-oscillator RMSE numbers use a different experiment.

## Migration checks

The comparison used Python 3.11, NumPy 2.4.6 and SciPy 1.17.1. The original
revisions are linked below. The same seeds and scan counts were used on
each side of the migration.

| Original revision | Workload | Maximum absolute difference |
| --- | --- | --- |
| [BP_Filters](https://github.com/BaiLiping/BP_Filters/tree/b2ac04c9e85f0511e16f58bac3d918cd6a4910de) | 1,172 reported state vectors | 8.53 × 10⁻¹⁴ in state components |
| [RFS_Filters](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b) | 3,132 reported state vectors | 1.14 × 10⁻¹³ in state components |
| [Radio_SLAM](https://github.com/BaiLiping/Radio_SLAM/tree/f7b7603819bb382d5e3fc938b4050e93d00114bd) | Six 40-frame demo runs | 2.17 × 10⁻¹² or less across numeric output fields |

For both tracker repositories run the following command at the checkout root,
using an environment containing that revision's dependencies. Repeat for
`--dimensions 2` and `3` and `--measurement-model cartesian` and `range-bearing`.
Choose a separate output file for each run.

```bash
python -m simulation --filters all --scenario crossing --scans 25 --seed 7 \
  --dimensions 3 --measurement-model range-bearing --output results/crossing-3d.csv
```

In BP_Filters also run `python -m simulation --scenario extended --scans 25 --seed 7`.
The CSV files report scores. The individual state vectors are available from
`simulation.experiment.run_trial(...).estimates` using the same options.

In Radio_SLAM run `python -m radio_slam demo --filter pmbm --output results/pmbm`
and repeat for `pmb`, `gnn-pmb`, `bp-ekf`, `bp-pf` and `isam2`. Compare saved
JSON, CSV and per-array NPZ results including particle ancestors. Integer
indices and counts must agree exactly. The migration checks used absolute and
relative tolerances of 10⁻¹⁰ for floating-point values. These are regression
checks on synthetic observations. They do not measure performance on real data.
