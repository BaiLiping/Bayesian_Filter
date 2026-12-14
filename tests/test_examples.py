"""Execute the examples as users would, without importing optional trackers."""

from pathlib import Path
from runpy import run_path

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_radar_comparison():
    scores = run_path(str(EXAMPLES / "track_3d.py"))["run"]()
    assert set(scores) == {"EKF", "UKF", "PF"}
    assert all(0 < score < 2 for score in scores.values())


def test_assignment_probabilities():
    p = run_path(str(EXAMPLES / "associate.py"))["run"]()
    np.testing.assert_allclose(sum(p.values()), 1.0)
    assert all(0 < weight < 1 for weight in p.values())


def test_turn_example():
    x, y, heading, speed, rate = run_path(str(EXAMPLES / "track_turn.py"))["run"]()
    assert 3 < x < 5 and -2 < y < 0 and -np.pi <= heading < 0
    assert 1 < speed < 3 and 0 < rate < 0.5


def test_pose_example():
    state = run_path(str(EXAMPLES / "track_pose.py"))["run"]()
    # At 2 m/s and 0.25 rad/s the vehicle follows an 8 m radius arc.
    angle = 0.25 * 2.5
    expected = [8 * np.sin(angle), 8 * (1 - np.cos(angle))]
    np.testing.assert_allclose(state.mean[:2], expected, atol=0.1)
    assert abs(state.mean[2] - angle) < 0.05


def test_score_oscillator():
    state = run_path(str(EXAMPLES / "track_oscillator.py"))["run"]()
    assert -0.25 < state.mean[0] < -0.1
    assert np.linalg.eigvalsh(state.covariance).min() > 0
    assert abs(state.central_moments[(3, 0)]) > 1e-6
