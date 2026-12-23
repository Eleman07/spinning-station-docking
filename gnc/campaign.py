"""Random cases and parallel Monte Carlo runs."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import quaternions as qt
from docking_sim import nominal, simulate
from params import J_SHUTTLE, M_SHUTTLE, OMEGA

CHUNK = 25
WORKERS = max(1, min(20, (os.cpu_count() or 4) - 4))
SCALARS = ("success", "cause", "time", "lateral", "angle", "closing", "rate",
           "propellant", "spin_time", "peak_force")


def dispersed(n, seed=68, omega=OMEGA, tilt=None, only=None):
    """Random cases. only = "initial" or "sensors" limits what is varied."""
    rng = np.random.default_rng(seed)
    c = nominal(n, omega=omega)
    deg = np.radians
    c["tilt"] = (deg(np.abs(rng.normal(0, 0.05, n))) if tilt is None
                 else np.broadcast_to(np.asarray(tilt, float), n).copy())
    c["ecc"] = rng.uniform(0, 0.01, n)
    c["ecc_phase"] = rng.uniform(0, 2 * np.pi, n)
    c["k"] = np.clip(rng.normal(0.95, 0.015, n), 0.9, 1.0)
    if only in (None, "initial"):
        c["position"] = c["position"] + rng.uniform(-5, 5, (n, 3))
        c["velocity"] = rng.normal(0, 0.05, (n, 3))
        c["attitude_error"] = deg(rng.normal(0, 1, (n, 3)))
        c["rate_error"] = deg(rng.normal(0, 0.1, (n, 3)))
        c["roll0"] = rng.uniform(0, 2 * np.pi, n)
    if only in (None, "sensors"):
        c["delay_error"] = rng.normal(0, 0.001, n)
        c["camera_bias"] = deg(rng.normal(0, 0.05, (n, 3)))
        c["accel_bias"] = rng.normal(0, 1e-3, (n, 3))
    if only is None:
        moments = J_SHUTTLE * (1 + rng.normal(0, 0.05, (n, 3)))
        axes = qt.from_rotvec(deg(rng.normal(0, 0.1, (n, 3))))
        R = np.stack([qt.rotate(axes, e) for e in np.eye(3)], axis=-1)
        c["J"] = R @ (moments[:, :, None] * np.swapaxes(R, 1, 2))
        c["mass"] = M_SHUTTLE * (1 + rng.normal(0, 0.02, n))
        c["com_offset"] = rng.normal(0, 0.01, (n, 3))
    return c


def _run(job):
    case, options = job
    r = simulate(case, **options)
    return {k: r[k] for k in SCALARS}


def run(case, **options):
    """Split the cases among the processor cores and join the results."""
    n = len(case["omega"])
    jobs = [({k: v[i:i + CHUNK] for k, v in case.items()},
             dict(options, seed=1000 + i)) for i in range(0, n, CHUNK)]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(_run, jobs))
    return {k: np.concatenate([p[k] for p in parts]) for k in SCALARS}


def summary(name, r):
    causes, counts = np.unique(r["cause"].astype(str), return_counts=True)
    print(f"{name}: success {r['success'].mean():.1%}  "
          + ", ".join(f"{c} {k}" for c, k in zip(causes, counts)))


def wilson(successes, n, z=1.96):
    """95 % confidence interval of a success probability."""
    p = successes / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half
