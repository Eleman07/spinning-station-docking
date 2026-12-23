"""Rigid body dynamics: state x = [q (4), omega (3)]."""
import numpy as np
import quaternions as qt


def dynamics(x, J, torque=0.0):
    q, w = x[..., :4], x[..., 4:]
    w_dot = (torque - qt.cross(w, J * w)) / J       # Euler's equation
    return np.concatenate([qt.derivative(q, w), w_dot], axis=-1)

def rk4_step(x, J, dt, torque=0.0):
    k1 = dynamics(x, J, torque)
    k2 = dynamics(x + dt / 2 * k1, J, torque)
    k3 = dynamics(x + dt / 2 * k2, J, torque)
    k4 = dynamics(x + dt * k3, J, torque)
    x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    x[..., :4] = qt.normalize(x[..., :4])
    return x


def simulate(x0, J, duration, dt):
    n = round(duration / dt)
    history = np.empty((n + 1,) + x0.shape)
    history[0] = x0
    for k in range(n):
        history[k + 1] = rk4_step(history[k], J, dt)
    return np.arange(n + 1) * dt, history


def energy(x, J):
    return 0.5 * np.sum(J * x[..., 4:]**2, axis=-1)


def angular_momentum(x, J):
    """In inertial axes: this is the vector that must stay constant."""
    return qt.rotate(x[..., :4], J * x[..., 4:])


def initial_state(omega, tilt=0.0):
    """Port along z; omega tilted by 'tilt' [rad] towards x."""
    s, c = np.sin(tilt), np.cos(tilt)
    return np.array([1, 0, 0, 0, omega * s, 0, omega * c], float)


def exact_solution(t, x0, J):
    """Free motion of an axisymmetric body (Jx = Jy)."""
    Jt, Jz = J[0], J[2]
    H = angular_momentum(x0, J)
    precession = np.linalg.norm(H) / Jt
    spin = -(Jz - Jt) / Jt * x0[6]
    a = qt.from_axis_angle(H, precession * t)
    b = qt.from_axis_angle([0, 0, 1], spin * t)
    return qt.multiply(qt.multiply(a, x0[:4]), b)
