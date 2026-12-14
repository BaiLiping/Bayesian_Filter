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
| `PlanarOdometry(speed, yaw_rate)` | x, y, heading | 3 | Independent position and heading disturbances at the end of the interval |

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

## Invariant Kalman filter

`InvariantKalmanFilter(PlanarOdometry(...), Cartesian(...))` implements a
left-invariant extended Kalman filter on SE(2), the group of planar poses.
It follows the position-fix example in
[Barrau and Bonnabel, Section 4.2.3](https://arxiv.org/pdf/1410.1465#page=16).

Use a `Gaussian` with mean `[x, y, heading]` and covariance in world coordinates.
Heading increases counterclockwise from +x and wraps into [−π, π). The sensor
measures world x and y. A full 2 × 2 sensor covariance can include correlated
position errors.

The [pose example](../examples/track_pose.py) uses a constant forward speed
and yaw rate. For changing odometry, pass the readings for each interval
with `step(state, xy, dt, control=(speed, yaw_rate))`. The same keyword works
with `predict`. Omitting `control` uses the motion model's defaults, both zero
for `PlanarOdometry()`. Pass `None` for a missing position fix. To estimate
speed and yaw rate as well, use `CoordinatedTurn` with the EKF or UKF.

The filter represents errors along the vehicle's forward and left axes and
in heading. For a body motion U over an interval, the error propagates by
the adjoint of U⁻¹, independent of the vehicle's starting pose. The motion
model adds discrete noise at the end of the interval with covariance
`dt * diag(position_std², position_std², heading_std²)`. The standard deviations
are in metres and radians per square root second.

For each fix, the filter rotates the position residual and sensor covariance
into the vehicle frame. It uses the constant observation Jacobian `[I₂ 0]`
and a Joseph covariance update. It applies the correction with the SE(2)
exponential, then expresses the covariance in world coordinates using the
corrected heading.

## Score Kalman filter

`ScoreKalmanFilter(motion, measurement, order=2)` implements the Euclidean
form of [Iwasaki et al., Algorithm 1](https://arxiv.org/pdf/2605.16644v2#page=7).
Cartesian positions, velocities and accelerations use ordinary real vectors.
The filter accepts `Static`, `ConstantVelocity`, `ConstantAcceleration` and
`PolynomialMotion`. Pair them with `Cartesian`, `LinearMeasurement` or
`PolynomialMeasurement`. Use the EKF, UKF or particle filter for
`CoordinatedTurn` and `RangeBearing`, which involve angles and nonpolynomial functions.

### State and order

Start with a `Gaussian`. At order 2 the filter returns a `Gaussian` and uses an
analytic information update. Higher orders return `ScoreMoments` with a mean,
covariance, detection metadata and central moments through degree K = 2r − 2
for order r. In two dimensions, `state.central_moments[(2, 1)]` is the
expectation of (x₁ − μ₁)²(x₂ − μ₂). Pass the state directly to the next call.
Use `state.moments()` only when you want a Gaussian summary.

### Models

In the [oscillator example](../examples/track_oscillator.py), the keys of
`PolynomialMotion.drift` give the powers of each state variable. Each value
gives that monomial's coefficient in every drift component. In the state
[position, velocity], `(2, 0): [0, -0.6]` contributes −0.6 position² to
acceleration. The model describes dx = f(x) dt + B dW. Pass the constant
matrix B as `diffusion`, or omit it for deterministic dynamics. The noise
covariance per unit time is B Bᵀ. Use `dimensions=` to identify the number
of leading position coordinates for a Cartesian observation.

`PolynomialMeasurement` uses the same exponent convention, with a vector of
coefficients for the observation channels. For example,
`PolynomialMeasurement({(2, 0): [1], (0, 2): [1]}, [[0.5]])` observes
x² + y² with additive Gaussian noise of variance 0.5. A degree-d observation
needs order r ≥ 2d so the negative log likelihood fits in the basis. This
example needs at least order 4. Squaring a noisy range reading changes the
noise distribution, so use this model only for noise defined on squared range.

### Prediction and recovery

Linear motion propagates the moments exactly with the model's discrete Q.
For polynomial drift the filter integrates the centered moment equations
using SciPy's DOP853 solver. It fits the score from the current moments and
holds it fixed while Stein's identity supplies any missing higher moments.
Each observation contributes its likelihood once. After recovery the filter
shifts all moments to the new mean.

- The default `recovery="full"` uses every coordinate and test monomial of
  degree 0 through K − 1, including constant tests. With Gaussian moments
  and a linear sensor it recovers the posterior analytically at any order.
- `recovery="directional"` selects the higher-order equations in the
  [authors' companion](https://arxiv.org/src/2605.16644v2/anc/score-kalman-filter-companion.zip)
  for comparisons. It uses tests of degree 1 through K containing the
  differentiated variable. Omitting the constant test can move the estimated
  mean away from an observation even with Gaussian input. Order 2 always
  uses analytic recovery.

Higher-order fits and recovery use dense matrices. Start with a low-dimensional
state, a nonsingular prior and well-scaled coordinates. Truncation is approximate.
Strongly nonlinear measurements can yield inconsistent moments, especially
with a broad prior and several possible states. A rank-deficient solve or
invalid covariance raises `ValueError`. A valid covariance alone does not
guarantee that every higher moment describes a realizable distribution.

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
