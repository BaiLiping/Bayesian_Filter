"""Planar polar and 3D spherical observation geometry in metres and radians."""

import numpy as np


def wrap(angle):
    """Signed shortest angular displacement."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def innovation(observed, expected):
    """Only azimuth is periodic. Elevation is measured above horizontal."""
    delta = np.subtract(observed, expected, dtype=float)
    delta[..., 1] = wrap(delta[..., 1])
    return delta


def spherical(displacement, *, derivatives=True):
    """Return range, bearing, optional elevation and the Cartesian Jacobian.

    Leading dimensions are batched. The mask is false on the vertical axis
    (including the origin), where there is no well-defined azimuth.
    """
    delta = np.asarray(displacement, dtype=float)
    if not delta.ndim or delta.shape[-1] not in (2, 3):
        raise ValueError("Expected 2D or 3D displacements")
    x, y = delta[..., 0], delta[..., 1]
    horizontal = np.hypot(x, y)
    valid = horizontal > 1e-10
    h = np.where(valid, horizontal, 1.0)
    distance = np.linalg.norm(delta, axis=-1)
    bearing = np.arctan2(y, x)
    values = [distance, bearing]
    if delta.shape[-1] == 3:
        values.append(np.arctan2(delta[..., 2], horizontal))
    value = np.stack(values, axis=-1)
    if not derivatives:
        return value, None, valid
    radial = delta / np.where(valid, distance, 1.0)[..., None]
    azimuth = np.zeros_like(delta)
    azimuth[..., 0] = -y / h**2
    azimuth[..., 1] = x / h**2
    if delta.shape[-1] == 2:
        jacobian = np.stack((radial, azimuth), axis=-2)
    else:
        z = delta[..., 2]
        elevation = np.stack((-x * z / h, -y * z / h, h), axis=-1)
        elevation /= (h**2 + z**2)[..., None]
        jacobian = np.stack((radial, azimuth, elevation), axis=-2)
    return value, np.where(valid[..., None, None], jacobian, 0.0), valid


def observe(points, model):
    """Map world positions into the sensor's measurement frame."""
    value, _, valid = spherical(np.asarray(points) - model.sensor_position, derivatives=False)
    if not np.all(valid):
        raise ValueError("Bearing is undefined on the sensor's vertical axis")
    value[..., 1] = wrap(value[..., 1] - model.sensor_yaw)
    return value


def cartesian(observations, model):
    """Invert range-bearing observations into world positions."""
    return from_spherical(observations, model.sensor_position, model.sensor_yaw)


def from_spherical(observations, position, yaw=0.0):
    """Convert radar coordinates to world coordinates, with optional sensor yaw."""
    dimensions = len(position)
    z = np.asarray(observations, dtype=float)
    if dimensions not in (2, 3) or not z.ndim or z.shape[-1] != dimensions:
        raise ValueError("Observation width must match the model dimensions")
    r = z[..., 0]
    bearing = z[..., 1] + yaw
    if dimensions == 2:
        offset = np.stack((r * np.cos(bearing), r * np.sin(bearing)), axis=-1)
    else:
        h = r * np.cos(z[..., 2])
        offset = np.stack(
            (h * np.cos(bearing), h * np.sin(bearing), r * np.sin(z[..., 2])), axis=-1
        )
    return offset + position
