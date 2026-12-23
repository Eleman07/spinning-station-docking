"""Quaternions [w, x, y, z], Hamilton convention, body -> inertial axes.
Components are on the last dimension, so (N, 4) arrays work too."""
import numpy as np


def cross(a, b):
    """Same as np.cross for 3D vectors, but several times faster."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2,
                     a0 * b1 - a1 * b0], axis=-1)


def multiply(p, q):
    pw, pv = p[..., :1], p[..., 1:]
    qw, qv = q[..., :1], q[..., 1:]
    w = pw * qw - np.sum(pv * qv, axis=-1, keepdims=True)
    v = pw * qv + qw * pv + cross(pv, qv)
    return np.concatenate([w, v], axis=-1)


def normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotate(q, v):
    """Take v from body axes to inertial axes."""
    u = 2 * cross(q[..., 1:], v)
    return v + q[..., :1] * u + cross(q[..., 1:], u)


def derivative(q, omega):
    """q_dot = 1/2 q * [0, omega], with omega in body axes."""
    zero = np.zeros_like(omega[..., :1])
    return 0.5 * multiply(q, np.concatenate([zero, omega], axis=-1))


def from_axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    half = np.asarray(angle, float)[..., None] / 2
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def angle_between(p, q):
    """Angle [rad] of the rotation that takes p to q."""
    r = multiply(p * np.array([1, -1, -1, -1]), q)
    return 2 * np.arctan2(np.linalg.norm(r[..., 1:], axis=-1),
                          np.abs(r[..., 0]))
    


def conjugate(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def to_rotvec(q):
    """Rotation vector: axis times angle [rad], always the short way."""
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(n, q[..., :1])
    return q[..., 1:] * np.where(n > 1e-12, angle / np.maximum(n, 1e-12), 2.0)


def from_rotvec(v):
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    # np.sinc(x) = sin(pi x) / (pi x), well defined at zero
    return np.concatenate([np.cos(angle / 2),
                           0.5 * np.sinc(angle / (2 * np.pi)) * v], axis=-1)