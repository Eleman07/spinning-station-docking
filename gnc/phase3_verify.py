"""Phase 3: complete approach with the true state. MPC against LQR."""
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
import numpy as np
from docking_sim import PHASES, nominal, simulate
from params import F_MAX, HOLD_GAP, RESULTS, V_MAX

TILT, ECC = np.radians(0.05), 0.005


def check_solver():
    """The batched ADMM must give the same command as OSQP."""
    import osqp
    import scipy.sparse as sp
    from mpc import MPC
    rng = np.random.default_rng(0)
    n = 100
    m = MPC(n)
    x0 = np.c_[rng.uniform(-15, 15, n), rng.uniform(-.8, .8, n)]
    low, high = m.bounds(x0, 0.9, V_MAX, 1e3)
    u = m.solve(x0, 0.9, V_MAX, 1e3)
    worst = 0
    for i in range(n):
        solver = osqp.OSQP()
        solver.setup(sp.csc_matrix(np.triu(m.H)), m.g @ x0[i],
                     sp.csc_matrix(m.C), low[i], high[i],
                     verbose=False, eps_abs=1e-7, eps_rel=1e-7,
                     max_iter=100000)
        worst = max(worst, abs(solver.solve().x[0] - u[i]))
    print(f"ADMM against OSQP: largest difference {worst:.1e} m/s^2")
    assert worst < 0.01


def job(name):
    case = nominal(tilt=TILT, ecc=ECC)
    if name == "Abort":                               # too much wobble
        case = nominal(tilt=np.radians(0.3), ecc=ECC)
    r = simulate(case, nav="true", record=True,
                 position="lqr" if name == "LQR" else "mpc")
    r.pop("station")
    return r


def main():
    check_solver()
    names = ("MPC", "LQR", "Abort")
    with ProcessPoolExecutor(3) as pool:
        runs = dict(zip(names, pool.map(job, names)))
    for name, r in runs.items():
        L = r["log"]
        align = L["phase"][:, 0] == 1
        speed = np.abs(L["v"][align, 0]).max()
        sat = (np.abs(L["force"][:, 0]).max(1) > 0.99 * F_MAX).mean() * 100
        print(f"{name:6s} {r['cause'][0]:8s} t={r['time'][0]:.1f} s  lateral="
              f"{1000*r['lateral'][0]:.2f} mm  angle="
              f"{np.degrees(r['angle'][0]):.4f} deg  max align speed="
              f"{speed:.2f} m/s  saturated {sat:.1f}% of the time  "
              f"propellant={r['propellant'][0]:.0f} kg")
    assert runs["MPC"]["success"][0] and not runs["Abort"]["success"][0]

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for name, r in runs.items():
        L = r["log"]
        t = L["t"]
        off = np.linalg.norm(L["p"][:, 0, :2], axis=1)
        ax[0, 0].plot(t, off, label=name)
        ax[0, 1].plot(t, np.abs(L["v"][:, 0]).max(1), label=name)
        ax[1, 0].plot(t, L["gap"][:, 0], label=name)
    L = runs["MPC"]["log"]
    ax[1, 1].plot(L["t"], np.abs(L["force"][:, 0]).max(1) / 1e3,
                  label="largest axis force, MPC", lw=.8)
    ax[1, 1].axhline(F_MAX / 1e3, color="k", ls="--", label="limit")
    phase = L["phase"][:, 0]
    for i in np.flatnonzero(np.diff(phase)):
        ax[1, 0].axvline(L["t"][i], color="0.7", lw=.8)
        ax[1, 0].text(L["t"][i] + 1, HOLD_GAP * 2.25, PHASES[phase[i + 1]],
                      rotation=90, va="top", fontsize=8)
    ax[0, 1].axhline(V_MAX, color="k", ls="--", label="limit")
    ax[0, 0].set(title="Distance from the spin axis", ylabel="[m]")
    ax[0, 1].set(title="Shuttle speed, fastest axis", ylabel="[m/s]")
    ax[1, 0].set(title="Gap between the ports", ylabel="[m]", ylim=(-1, 35))
    ax[1, 1].set(title="Thruster force", ylabel="[kN]")
    for a in ax.flat:
        a.set_xlabel("Time [s]")
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.savefig(RESULTS / "phase3_verify.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
