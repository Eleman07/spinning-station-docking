"""Position control in inertial axes: batched linear MPC and LQR baseline.

Every axis of every shuttle is a double integrator with the same matrices, so
all the quadratic programs share one factorization and are solved together with
ADMM (the algorithm behind OSQP). Decision variables: the N accelerations."""
import numpy as np
from scipy.linalg import block_diag, solve_discrete_are

DT_MPC = 0.2                          # MPC period [s]
N = 25                                # horizon: 5 s
MAX_POS, MAX_VEL, MAX_ACC = 0.05, 0.10, 0.30     # Bryson weights
ITERATIONS = 60


def double_integrator(dt=DT_MPC):
    return np.array([[1, dt], [0, 1]]), np.array([[dt**2 / 2], [dt]])


def lqr(dt=DT_MPC):
    A, B = double_integrator(dt)
    Q, R = np.diag([MAX_POS**-2.0, MAX_VEL**-2.0]), np.array([[MAX_ACC**-2.0]])
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0], P, Q, R


class MPC:
    def __init__(self, problems):
        A, B = double_integrator()
        self.K, P, Q, R = lqr()
        # stacked prediction: X = F x0 + G U, X = [pos1, vel1, pos2, ...]
        F, G = np.zeros((2 * N, 2)), np.zeros((2 * N, N))
        for i in range(N):
            F[2*i:2*i+2] = np.linalg.matrix_power(A, i + 1)
            for j in range(i + 1):
                G[2*i:2*i+2, j] = (np.linalg.matrix_power(A, i - j) @ B)[:, 0]
        Qs = block_diag(*[Q] * (N - 1), P)
        scale = MAX_ACC**2                           # better conditioning
        self.H = scale * (G.T @ Qs @ G + np.kron(np.eye(N), R))
        self.g = scale * (G.T @ Qs @ F)
        self.F, self.G = F, G
        # constraints: acceleration, velocity, position
        self.C = np.vstack([np.eye(N), G[1::2], G[0::2]])
        self.D = np.vstack([np.zeros((N, 2)), F[1::2], F[0::2]])
        self.rho = np.r_[np.full(N, 1.0), np.full(N, 50.0), np.full(N, 20.0)]
        self.sigma = 1e-6
        self.M = np.linalg.inv(self.H + self.sigma * np.eye(N)
                               + self.C.T @ (self.rho[:, None] * self.C))
        self.U = np.zeros((problems, N))
        self.z = np.zeros((problems, 3 * N))
        self.y = np.zeros((problems, 3 * N))

    def bounds(self, x0, u_max, v_max, p_max):
        """Limits on [U, velocities, positions]: one value per problem."""
        def spread(v):
            v = np.asarray(v, float)
            v = v[..., None] if v.ndim < 2 else v
            return np.broadcast_to(v, (len(x0), N))
        u_max, v_max = spread(u_max), spread(v_max)
        # a state already outside must come back as fast as the thrust allows
        slow = 0.9 * u_max * DT_MPC * np.arange(1, N + 1)
        v_high = np.maximum(v_max, x0[:, 1:] - slow)
        v_low = np.minimum(-v_max, x0[:, 1:] + slow)
        high = np.hstack([u_max, v_high, spread(p_max)])
        low = np.hstack([-u_max, v_low, -spread(p_max)])
        # the first positions are already decided by the present state
        low[:, 2*N:2*N + 3], high[:, 2*N:2*N + 3] = -1e3, 1e3
        shift = x0 @ self.D.T
        return low - shift, high - shift

    def solve(self, x0, u_max, v_max, p_max, iterations=ITERATIONS):
        low, high = self.bounds(x0, u_max, v_max, p_max)
        q = x0 @ self.g.T
        U, z, y = self.U, self.z, self.y
        for _ in range(iterations):
            U = (self.sigma * U - q + (self.rho * z - y) @ self.C) @ self.M
            CU = U @ self.C.T
            z = np.clip(CU + y / self.rho, low, high)
            y = y + self.rho * (CU - z)
        self.U, self.z, self.y = U, z, y
        return np.clip(U[:, 0], -np.asarray(u_max), u_max)
