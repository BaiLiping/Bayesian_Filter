# Bayesian Filter

Build a tracker from a motion model, a sensor and a filter. The Python package
uses NumPy and SciPy. It runs independently of GTSAM and the multi-target trackers.

[Model guide](docs/models.md) · [Examples](examples/) · [Verification](docs/verification.md) · [MIT license](LICENSE)

## Track a target in 3D

Use Git and Python 3.10 or later. To install the first release in an existing environment, run

```bash
python -m pip install "bayesian-filter @ git+https://github.com/BaiLiping/Bayesian_Filter.git@v0.1.0"
```

A radar sees three coordinates. The filter estimates six, including the three
velocity components. The same models work with the EKF, UKF and particle filter.

```python
import numpy as np
from bayesian_filter import ExtendedKalmanFilter, Gaussian
from bayesian_filter.measurement import RangeBearing
from bayesian_filter.motion import ConstantVelocity

motion = ConstantVelocity(dimensions=3, acceleration_std=0.15)
radar = RangeBearing(
    dimensions=3,
    sensor_position=(0, 0, 10),
    range_std=0.8,
    azimuth_std_deg=0.7,
    elevation_std_deg=0.7,
)
ekf = ExtendedKalmanFilter(motion, radar)
prior = Gaussian([35, 18, 4, 2, 0.5, 0.1], np.diag([4, 4, 4, 0.25, 0.25, 0.04]))

# One scan with range in metres and both angles in radians.
posterior = ekf.step(prior, [40.7, 0.47, -0.15], dt=0.5)
print(posterior.mean[:3])
print(posterior.covariance[:3, :3])
```

Use `predict(state, dt)` and `update(state, measurement)` separately for multiple
observations at the same time. Passing `None` to `step` advances the clock by
one prediction interval without a measurement update.

## Choose a filter

| Filter | State | Good starting point |
| --- | --- | --- |
| [KalmanFilter](bayesian_filter/filters/kalman.py) | Gaussian | Linear dynamics and a Cartesian sensor or an observation matrix |
| [ExtendedKalmanFilter](bayesian_filter/filters/kalman.py) | Gaussian | A differentiable model with an analytic Jacobian |
| [InvariantKalmanFilter](bayesian_filter/filters/invariant_kalman.py) | Gaussian pose on SE(2) | Estimate planar position and heading from odometry and Cartesian position fixes |
| [UnscentedKalmanFilter](bayesian_filter/filters/unscented_kalman.py) | Gaussian | Nonlinear motion or observations using sigma points |
| [ScoreKalmanFilter](bayesian_filter/filters/score_kalman.py) | Gaussian or `ScoreMoments` | Linear or polynomial systems where higher moments affect tracking |
| [ParticleFilter](bayesian_filter/filters/particle.py) | Weighted samples | Non-Gaussian beliefs using bootstrap prediction and systematic resampling |

Install from [this checkout](#run-the-examples-and-tests) to use the invariant
and score Kalman filters. Both were added after v0.1.0.

### Invariant Kalman filter

The left-invariant extended Kalman filter (InEKF) tracks `[x, y, heading]`.
Give it a forward speed in m/s and a yaw rate in rad/s. As the vehicle moves,
position fixes can also correct its heading.

```python
import numpy as np
from bayesian_filter import Gaussian, InvariantKalmanFilter
from bayesian_filter.measurement import Cartesian
from bayesian_filter.motion import PlanarOdometry

motion = PlanarOdometry(speed=2.0, yaw_rate=0.25, position_std=0.05, heading_std=0.02)
inekf = InvariantKalmanFilter(motion, Cartesian(std=0.2))
state = Gaussian([0, 0, 0.2], np.diag([0.3**2, 0.3**2, 0.35**2]))
state = inekf.step(state, [1.04, 0.02], dt=0.5)
print(state.mean)
```

See the [pose example](examples/track_pose.py) for a missed fix and the
[model guide](docs/models.md#invariant-kalman-filter) for coordinate conventions.

### Score Kalman filter

The [Score Kalman filter](https://arxiv.org/abs/2605.16644v2) uses the same
`predict`, `update` and `step` methods. The default `order=2` gives the Kalman
result on linear Gaussian models. Try `order=3` to track skewness and fourth
moments in a nonlinear oscillator.

```python
import numpy as np
from bayesian_filter import Gaussian, ScoreKalmanFilter
from bayesian_filter.measurement import LinearMeasurement
from bayesian_filter.motion import PolynomialMotion

# State [position, velocity]. The restoring force includes -0.6 position².
motion = PolynomialMotion(
    drift={(0, 1): [1, -0.3], (1, 0): [0, -1], (2, 0): [0, -0.6]},
    diffusion=[[0], [0.4]],
)
sensor = LinearMeasurement([[1, 0]], [[0.3**2]])
skf = ScoreKalmanFilter(motion, sensor, order=3)
state = Gaussian([0.3, 0], 0.15**2 * np.eye(2))
state = skf.step(state, [0.45], dt=0.15)
print(state.mean, state.central_moments[(3, 0)])
```

Keep the returned state for the next scan. See the [model guide](docs/models.md#score-kalman-filter)
for supported sensors, recovery choices and limitations.

## Find the shared code

| Package | Contents |
| --- | --- |
| [distributions](bayesian_filter/distributions/) | Gaussian states, mixtures, weighted particles, central moments, sampling and moment matching |
| [motion](bayesian_filter/motion/) | Static points, constant velocity, constant acceleration, coordinated turns, planar odometry and polynomial drift |
| [measurement](bayesian_filter/measurement/) | Cartesian, linear and polynomial observations, range, azimuth and elevation |
| [association](bayesian_filter/association/) | Gaussian scores, Mahalanobis and chi-square gates, point-target sum-product messages |
| [metrics](bayesian_filter/metrics/) | GOSPA and OSPA for unordered sets, RMSE for paired estimates |

[BP_Filters](https://github.com/BaiLiping/BP_Filters) and
[RFS_Filters](https://github.com/BaiLiping/RFS_Filters) keep their own track
management and multi-target inference. [Radio_SLAM](https://github.com/BaiLiping/Radio_SLAM)
uses the same distributions, geometry and scoring for its radio observations.
The iSAM2 solver and its one-to-one global nearest neighbour assignment live there.

## Run the examples and tests

```bash
git clone https://github.com/BaiLiping/Bayesian_Filter.git
cd Bayesian_Filter
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python examples/track_3d.py
python examples/track_turn.py
python examples/track_pose.py
python examples/track_oscillator.py
python examples/associate.py
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

The [3D example](examples/track_3d.py) evaluates three filters on the same
40 scans, including two missing observations. The [turn example](examples/track_turn.py)
crosses the heading wrap boundary. The [oscillator example](examples/track_oscillator.py)
uses the SKF to infer velocity from 25 noisy positions. The [association example](examples/associate.py)
shows two ways to express the same competing measurement weights.

See the [source acknowledgments](THIRD_PARTY_NOTICES.md) for implementation history.
