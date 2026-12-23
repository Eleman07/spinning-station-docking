"""Phase 2 guidance: where the shuttle must point at every instant."""
import numpy as np
import quaternions as qt
from params import J_STATION, OMEGA, T_BLEND, T_SPINUP

Z = np.array([0.0, 0.0, 1.0])


def smoothstep(u):
    """From 0 to 1 with zero velocity and acceleration at both ends."""
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


class Station:
    """Exact motion of N free stations, one for each tilt [rad]."""

    def __init__(self, tilt, J=J_STATION, omega=OMEGA):
        tilt = np.atleast_1d(np.asarray(tilt, float))
        Jt, Jz = J[0], J[2]
        wx, wz = omega * np.sin(tilt), omega * np.cos(tilt)
        self.wx, self.wz = wx, wz
        H = np.stack([Jt * wx, 0 * wx, Jz * wz], axis=-1)
        self.axis = H / np.linalg.norm(H, axis=-1, keepdims=True)
        self.precession = np.linalg.norm(H, axis=-1) / Jt
        self.spin = -(Jz - Jt) / Jt * wz
        self.mean_rate = self.precession + self.spin
        cone = np.arctan2(H[:, 0], H[:, 2])
        self.align = qt.from_axis_angle([0, 1, 0], cone)   # z -> mean axis

    def attitude(self, t):
        return qt.multiply(qt.from_axis_angle(self.axis, self.precession * t),
                           qt.from_axis_angle(Z, self.spin * t))

    def rate(self, t):
        """Angular rate in body axes."""
        a = -self.spin * t
        return np.stack([self.wx * np.cos(a), self.wx * np.sin(a), self.wz],
                        axis=-1)

    def mean_attitude(self, t):
        """Same rotation without the wobble."""
        return qt.multiply(self.align,
                           qt.from_axis_angle(Z, self.mean_rate * t))


class Reference:
    """Spin up about the mean axis, then (if follow) copy the wobble."""

    def __init__(self, station, roll0=0.0, follow=True):
        self.station, self.follow = station, follow
        # choose T so that the port phase matches with no extra turns
        rate = station.mean_rate
        roll0 = np.mod(roll0, 2 * np.pi)
        k = np.ceil((rate * T_SPINUP / 2 - roll0) / (2 * np.pi))
        self.T = 2 * (roll0 + 2 * np.pi * k) / rate

    def attitude(self, t):
        st = self.station
        t = max(t, 0.0)                              # at rest before t = 0
        u = np.clip(t / self.T, 0, 1)
        lag = st.mean_rate * self.T * (0.5 - u + 2.5*u**4 - 3*u**5 + u**6)
        q = qt.multiply(st.mean_attitude(t), qt.from_axis_angle(Z, lag))
        if self.follow:
            b = smoothstep((t - self.T) / T_BLEND)[:, None]
            wobble = qt.to_rotvec(qt.multiply(
                qt.conjugate(st.mean_attitude(t)), st.attitude(t)))
            q = qt.multiply(q, qt.from_rotvec(b * wobble))
        return q


def motion(attitude, t, eps=2e-3):
    """Attitude, rate and acceleration (body axes) of any attitude(t)."""
    q = attitude(t)
    after = qt.to_rotvec(qt.multiply(qt.conjugate(q), attitude(t + eps)))
    before = qt.to_rotvec(qt.multiply(qt.conjugate(attitude(t - eps)), q))
    return q, (after + before) / (2 * eps), (after - before) / eps**2
