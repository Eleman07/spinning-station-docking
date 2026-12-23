"""Relative navigation: free-spinning station model and multiplicative EKF.

The filter runs at the time the picture was taken; the estimate is then
propagated forward with the closed-form torque-free motion."""
import numpy as np
import quaternions as qt
from guidance import Z

SIGMA_ATT = np.radians(0.15)          # camera attitude noise [rad]
FREEZE = 250                          # updates before estimating k
SIGMA_POS = 0.005                     # camera position noise at contact [m]
SIGMA_POS_RANGE = 0.002               # plus this fraction of the range


class Spinner:
    """Torque-free motion of an axisymmetric body from a state at time t0.
    k = (Jz - Jt) / Jt is the only inertia parameter that matters."""

    def __init__(self, q, w, k, t0=0.0):
        self.q, self.w, self.k, self.t0 = q, w, k, t0
        h = np.stack([w[:, 0], w[:, 1], (1 + k) * w[:, 2]], axis=-1)
        self.precession = np.linalg.norm(h, axis=-1)
        self.axis = qt.rotate(q, h / self.precession[:, None])
        self.spin = -k * w[:, 2]
        self.mean_rate = self.precession + self.spin
        self.h = h / self.precession[:, None]        # mean axis, body frame

    def attitude(self, t):
        s = t - self.t0
        return qt.multiply(
            qt.multiply(qt.from_axis_angle(self.axis, self.precession * s),
                        self.q), qt.from_axis_angle(Z, self.spin * s))

    def turn(self, v, t):
        """Vector v (body axes, at t0) turned about z by the nutation."""
        a = -self.spin * (t - self.t0)
        c, s = np.cos(a), np.sin(a)
        return np.stack([c * v[:, 0] - s * v[:, 1],
                         s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=-1)

    def rate(self, t):
        return self.turn(self.w, t)

    def mean_attitude(self, t):
        """Frame with z on the mean spin axis, without the wobble."""
        n = self.turn(self.h, t)
        tilt = np.stack([1 + n[:, 2], -n[:, 1], n[:, 0], 0 * n[:, 0]], axis=-1)
        return qt.multiply(self.attitude(t), qt.normalize(tilt))


def skew(v):
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def matrix(q):
    return np.stack([qt.rotate(q, e) for e in np.eye(3)], axis=-1)


class StationFilter:
    """Error state: attitude (3), rate (3), k (1), center of mass position
    and velocity in the shuttle's inertial navigation frame (6), port
    eccentricity (2). Total 15."""
    TH, W, K = slice(0, 3), slice(3, 6), 6
    C, V, E = slice(7, 10), slice(10, 13), slice(13, 15)

    def __init__(self, q, w, position, height, sigma_w):
        n = len(q)
        self.q, self.w = q, w
        self.k = np.full(n, 0.95)
        self.updates = 0
        self.c, self.v = position - height * qt.rotate(q, Z), np.zeros((n, 3))
        self.e = np.zeros((n, 2))
        self.height = height
        s = np.r_[np.full(3, 2 * SIGMA_ATT), np.full(3, sigma_w), 0.03,
                  np.full(3, 0.3), np.full(3, 0.05), np.full(2, 0.02)]
        self.P = np.tile(np.diag(s**2), (n, 1, 1))

    def predict(self, dt):
        w, k = self.w, self.k
        spinner = Spinner(self.q, w, k)
        A = np.zeros((len(w), 3, 3))
        A[:, 0, 1], A[:, 0, 2] = -k * w[:, 2], -k * w[:, 1]
        A[:, 1, 0], A[:, 1, 2] = k * w[:, 2], k * w[:, 0]
        W, eye = skew(w), np.eye(3)
        F = np.tile(np.eye(15), (len(w), 1, 1))
        F[:, self.TH, self.TH] = eye - W * dt + W @ W * dt**2 / 2
        F[:, self.TH, self.W] = eye * dt - W * dt**2 / 2
        F[:, self.W, self.W] = eye + A * dt + A @ A * dt**2 / 2
        F[:, 3, self.K] = -w[:, 1] * w[:, 2] * dt
        F[:, 4, self.K] = w[:, 2] * w[:, 0] * dt
        F[:, self.C, self.V] = eye * dt
        self.q = spinner.attitude(dt)
        self.w = spinner.rate(dt)
        self.c = self.c + self.v * dt
        noise = np.r_[np.full(3, 1e-5), np.full(3, 1e-5), 1e-6,
                      np.full(3, 1e-5), np.full(3, 2e-3), np.full(2, 1e-6)]
        self.P = F @ self.P @ np.swapaxes(F, 1, 2) + np.diag(noise**2 * dt)

    def update(self, q_meas, p_meas, sigma_pos):
        R = matrix(self.q)
        arm = np.concatenate([self.e, np.full((len(self.e), 1), self.height)],
                             axis=-1)
        H = np.zeros((len(R), 6, 15))
        H[:, 0:3, self.TH] = np.eye(3)
        H[:, 3:6, self.C] = np.eye(3)
        H[:, 3:6, self.TH] = -R @ skew(arm)
        H[:, 3:6, self.E] = R[:, :, :2]
        residual = np.concatenate([
            qt.to_rotvec(qt.multiply(qt.conjugate(self.q), q_meas)),
            p_meas - self.c - np.matvec(R, arm)], axis=-1)
        noise = np.concatenate([np.full((len(R), 3), SIGMA_ATT),
                                np.repeat(sigma_pos[:, None], 3, 1)], axis=-1)
        HP = H @ self.P
        S = HP @ np.swapaxes(H, 1, 2) + noise[:, :, None]**2 * np.eye(6)
        gain = np.swapaxes(np.linalg.solve(S, HP), 1, 2)
        # Early on the rate is poorly known and would bias the inertia ratio:
        # keep k (and its covariance) frozen for the first seconds.
        self.updates += 1
        if self.updates < FREEZE:
            gain[:, self.K] = 0.0
        dx = np.matvec(gain, residual)
        IKH = np.eye(15) - gain @ H                  # valid for any gain
        self.P = (IKH @ self.P @ np.swapaxes(IKH, 1, 2) + (
            gain * noise[:, None, :]**2) @ np.swapaxes(gain, 1, 2))
        self.P = (self.P + np.swapaxes(self.P, 1, 2)) / 2
        self.q = qt.normalize(qt.multiply(self.q,
                                          qt.from_rotvec(dx[:, self.TH])))
        self.w = self.w + dx[:, self.W]
        self.k = np.clip(self.k + dx[:, self.K], 0.5, 1.0)
        self.c = self.c + dx[:, self.C]
        self.v = self.v + dx[:, self.V]
        self.e = self.e + dx[:, self.E]
