# Choosing a model

[Quick start](../README.md) · [Numerical checks](verification.md)

Space, state and observation dimensions have different meanings. A 2D
coordinated turn has five state variables. A range-only linear projection
along a fixed axis can have one observation even when the state has six variables.
Use rows for samples and the final axis for coordinates.

## Motion

| Model | State order | State width | Disturbance |
| --- | --- | --- | --- |
| `Static(d)` | position | d | Optional random walk, `drift_std` per square root second |
| `ConstantVelocity(d)` | position, velocity | 2d | Independent acceleration per axis held over the interval |
| `ConstantAcceleration(d)` | position, velocity, acceleration | 3d | Independent jerk per axis held over the interval |
| `CoordinatedTurn()` | x, y, heading, speed, yaw rate | 5 | Speed and yaw rate disturbances at the end of the interval |

Here d is 2 or 3. Each block uses x, y and optional z, in that order. Time is
in seconds. Distances are in metres and headings in radians. A transition
requires `dt > 0`. Use a direct update for an observation at the prior time.

For constant velocity, the same acceleration draw contributes to position
and velocity. With identity I and acceleration standard deviation σ,

```text
F = [[I, dt I], [0, I]]
B = σ [[dt² I / 2], [dt I]]
Q = B Bᵀ
```

A particle filter uses `noise_factor(dt)` to sample with B. A Gaussian filter
uses `process_covariance(dt)` to add Q. A thin B also represents singular Q.

## Measurements

- `Cartesian(dimensions=3, std=(1, 1, 2))` observes the first three state
  components with independent errors. Pass `covariance=` for correlated errors.
- `LinearMeasurement(matrix=H, covariance=R)` accepts a rectangular matrix
  with one column per state variable. It can measure velocity or a single axis.
- `RangeBearing` measures range and azimuth in 2D, plus elevation in 3D.
  Azimuth increases from +x toward +y and is relative to sensor yaw. Elevation
  is above horizontal. The residual wraps azimuth into [−π, π).
  `sensor_yaw`, observations and full covariances use radians. Only arguments
  ending in `_deg` take degrees. A full covariance overrides standard deviations.

`radar.inverse(z)` returns a position. `radar.project(x)` accepts either one state
or rows of states. Azimuth is undefined on the sensor's vertical axis. Use
`spherical(displacements)` to obtain a validity mask along with predictions and
Jacobians for mixed batches. Models with full measurement covariance require
positive definite R.

## Distribution and filter conventions

- `Gaussian(mean, covariance)` carries a vector and a matching square matrix.
  An optional third argument carries observation metadata through a prediction.
  A Gaussian prior can have deterministic coordinates. A density evaluation
  requires nonsingular covariance.
- `GaussianMixture(components, weights)` normalizes component weights.
  `moments()` includes the scatter of component means. Keep the total mass of a
  Poisson intensity separately. The strongest component supplies metadata.
- `Particles(samples, weights=None)` uses uniform weights by default. Use
  `moments(angles=(2,))` for circular heading in a coordinated-turn state.
  A particle update returns weighted samples. Before the next prediction the
  filter resamples when `effective_size < resample_ratio * sample_count`.
- KF and EKF use Joseph-form covariance updates. The additive-noise UKF creates
  fresh sigma points after prediction so measurement projection includes Q.
  Its defaults are α = 1, β = 2 and κ = 0. For a strongly multimodal state,
  individual particles can preserve distinct possibilities.

## Association and gating

`chi_square_gate(probability, measurement_dim)` returns a threshold on the
**squared** Mahalanobis distance. A 95% gate for two measurement components is
about 5.991. Use the innovation covariance H P Hᵀ + R and wrap angular residuals
before scoring. The single-target filter update assumes a selected observation.
The caller chooses which observations to gate.

For point targets, `sum_product(miss, hit, unused_weight)` accepts N positive
miss weights, an N × M nonnegative matrix and M positive unassigned weights.
A zero hit removes an edge. Each track and each observation can have at most
one partner. A column's remaining probability includes both new targets and
clutter. The [two-track example](../examples/associate.py) splits that probability.

The same graph accepts absolute weights or weights divided by the clutter
density of each column. Divide both hit and unassigned weights together.
The individual messages depend on units. Association probabilities at
convergence agree up to numerical tolerance. On a graph with cycles, inspect
`converged` and `iterations`. Loopy sum-product is approximate.

## Extend the models

For EKF, UKF and particle filters a motion object exposes `state_dim`,
`dimensions`, `angle_indices` and `transition(x, dt)`. Gaussian filters use
`process_covariance(dt)`, EKF uses `jacobian(x, dt)` and particles use
`noise_factor(dt)`. A sensor provides `measurement_dim`, `covariance`,
`angle_indices`, `project(x)` and `residual(observed, expected)`. EKF also needs
`jacobian(x)`. Support batched state rows for UKF and particle filtering.
See [the nonlinear UKF check](../tests/test_filters.py) for a scalar sensor.
