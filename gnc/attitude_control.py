"""LQR attitude control with feedforward and integral action."""
import numpy as np
from scipy.linalg import solve_discrete_are
import quaternions as qt
from params import DT_CTRL, J_SHUTTLE

# Bryson's rule: weight = 1 / (largest acceptable value)^2
MAX_INTEGRAL = np.radians(0.5)        # [rad s]
MAX_ERROR = np.radians(0.5)           # [rad]
MAX_ERROR_RATE = np.radians(1.0)      # [rad/s]
MAX_ACCEL = np.radians(10.0)          # [rad/s^2]


def lqr_gain(integral=True, dt=DT_CTRL):
    """After feedforward each axis is a double integrator with the same
    gain. State: [integral of angle, angle, rate], input: acceleration."""
    A = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
    B = np.array([[dt**3 / 6], [dt**2 / 2], [dt]])
    Q = np.diag(np.array([MAX_INTEGRAL, MAX_ERROR, MAX_ERROR_RATE])**-2.0)
    R = np.array([[MAX_ACCEL**-2.0]])
    s = slice(0 if integral else 1, 3)
    A, B, Q = A[s, s], B[s], Q[s, s]
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]
    poles = np.linalg.eigvals(A - B @ K[None, :])
    return (K if integral else np.r_[0.0, K]), poles


class AttitudeController:
    def __init__(self, n, integral=True, J=J_SHUTTLE):
        self.K, self.poles = lqr_gain(integral)
        self.J = J                                   # nominal, not the true one
        self.sum = np.zeros((n, 3))

    def torque(self, q, w, q_ref, w_ref, a_ref, lead=DT_CTRL / 2,
               limit=np.inf):
        dq = qt.multiply(qt.conjugate(q_ref), q)
        back = qt.conjugate(dq)                      # reference -> body axes
        angle = qt.to_rotvec(dq)
        wr = qt.rotate(back, w_ref)
        rate = w - wr
        ki, kp, kd = self.K
        a_ff = qt.rotate(back, a_ref) - qt.cross(rate, wr)
        accel = a_ff - ki * self.sum - kp * angle - kd * rate
        w_mid = w + a_ff * lead                      # when the torque acts
        torque = qt.cross(w_mid, self.J * w_mid) + self.J * accel
        # anti-windup: stop integrating on the axes that are saturated
        self.sum = self.sum + angle * DT_CTRL * (np.abs(torque) < limit)
        return np.clip(torque, -limit, limit)
