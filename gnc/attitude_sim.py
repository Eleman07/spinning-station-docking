"""Closed loop attitude simulation for N shuttles at the same time."""
import numpy as np
import quaternions as qt
from attitude_control import AttitudeController
from guidance import Reference, Station, motion
from params import DT_CTRL, J_SHUTTLE

SUBSTEPS = 4                                         # RK4 steps per command


def dynamics(x, J, J_inv, torque):
    """As in rigid_body, but with a full 3x3 inertia matrix."""
    q, w = x[:, :4], x[:, 4:]
    w_dot = np.matvec(J_inv, torque - qt.cross(w, np.matvec(J, w)))
    return np.concatenate([qt.derivative(q, w), w_dot], axis=-1)


def rk4_step(x, J, J_inv, torque, dt):
    k1 = dynamics(x, J, J_inv, torque)
    k2 = dynamics(x + dt / 2 * k1, J, J_inv, torque)
    k3 = dynamics(x + dt / 2 * k2, J, J_inv, torque)
    k4 = dynamics(x + dt * k3, J, J_inv, torque)
    x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    x[:, :4] = qt.normalize(x[:, :4])
    return x


def simulate(tilt, duration=95.0, J_true=None, attitude_error=None,
             rate_error=None, roll0=0.0, follow=True, integral=True):
    station = Station(tilt)
    n = len(station.mean_rate)
    J = np.tile(np.diag(J_SHUTTLE), (n, 1, 1)) if J_true is None else J_true
    J_inv = np.linalg.inv(J)
    ref = Reference(station, np.broadcast_to(roll0, n), follow)
    ctrl = AttitudeController(n, integral)
    q0 = ref.attitude(0.0)
    if attitude_error is not None:
        q0 = qt.multiply(q0, qt.from_rotvec(attitude_error))
    w0 = np.zeros((n, 3)) if rate_error is None else rate_error
    x = np.concatenate([q0, w0], axis=-1)

    steps = round(duration / DT_CTRL)
    keys = ("torque", "ref_error", "angle", "rate", "q")
    log = {k: [] for k in keys}
    for k in range(steps):
        t = k * DT_CTRL
        q, w = x[:, :4], x[:, 4:]
        # command: feedforward taken at the middle of the hold period
        q_ref, w_ref, _ = motion(ref.attitude, t)
        _, _, a_ref = motion(ref.attitude, t + DT_CTRL / 2)
        torque = ctrl.torque(q, w, q_ref, w_ref, a_ref)
        # errors relative to the real port, wobble included
        q_st, w_st = station.attitude(t), station.rate(t)
        dw = qt.rotate(q, w) - qt.rotate(q_st, w_st)
        values = (torque, qt.angle_between(q_ref, q),
                  qt.angle_between(q_st, q), np.linalg.norm(dw, axis=-1), q)
        for key, v in zip(keys, values):
            log[key].append(v)
        for _ in range(SUBSTEPS):
            x = rk4_step(x, J, J_inv, torque, DT_CTRL / SUBSTEPS)
    out = {k: np.array(v) for k, v in log.items()}
    out["t"] = np.arange(steps) * DT_CTRL
    out["T"] = ref.T
    out["station"] = station
    return out