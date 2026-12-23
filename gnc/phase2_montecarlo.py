"""Phase 2: 500 shuttles whose real inertia the controller does not know.
Takes about one minute."""
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
import numpy as np
import quaternions as qt
from attitude_sim import simulate
from params import J_SHUTTLE, MAX_ANGLE, MAX_RATE, RESULTS

N = 500


def samples():
    rng = np.random.default_rng(68)                   # repeatable
    moments = J_SHUTTLE * (1 + rng.normal(0, 0.05, (N, 3)))     # 5 %
    tilt_axes = qt.from_rotvec(np.radians(rng.normal(0, 0.1, (N, 3))))
    R = np.stack([qt.rotate(tilt_axes, e) for e in np.eye(3)], axis=-1)
    J = R @ (moments[:, :, None] * np.swapaxes(R, 1, 2))
    return dict(
        J_true=J,
        tilt=np.radians(np.abs(rng.normal(0, 1, N))),           # station
        attitude_error=np.radians(rng.normal(0, 3, (N, 3))),
        rate_error=np.radians(rng.normal(0, 0.5, (N, 3))),
        roll0=rng.uniform(0, 2 * np.pi, N))


def run(integral):
    r = simulate(integral=integral, **samples())
    end = r["t"] >= r["t"][-1] - 10                   # last 10 seconds
    return (r["angle"][end].max(axis=0), r["rate"][end].max(axis=0),
            np.abs(r["torque"][end]).max(axis=(0, 2)))


def main():
    names = ("LQR", "LQR + integral")
    with ProcessPoolExecutor(2) as pool:
        results = dict(zip(names, pool.map(run, (False, True))))
    for name, (angle, rate, _) in results.items():
        a, w = angle < MAX_ANGLE, rate < MAX_RATE
        print(f"{name:15s} angle ok {a.mean():6.1%}   rate ok {w.mean():6.1%}"
              f"   both {(a & w).mean():6.1%}   angle median "
              f"{np.degrees(np.median(angle)):.3f}, max "
              f"{np.degrees(angle.max()):.2f} deg")
    tilt = np.degrees(samples()["tilt"])
    angle, rate, torque = results["LQR + integral"]
    ok = (angle < MAX_ANGLE) & (rate < MAX_RATE)
    for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 9)):
        s = (tilt >= lo) & (tilt < hi)
        print(f"tilt {lo}-{hi} deg: {ok[s].mean():6.1%} of {s.sum()}")
    assert (angle < MAX_ANGLE).all()

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    bins = np.logspace(-3, 2, 40)
    for name, (a, _, _) in results.items():
        ax[0].hist(np.degrees(a), bins, alpha=0.6, label=name)
    ax[0].axvline(np.degrees(MAX_ANGLE), color="k", ls="--", label="limit")
    ax[0].set(xscale="log", title="Final attitude error",
              xlabel="Angle [deg]", ylabel="Number of runs")
    ax[0].legend()
    for s, name in ((ok, "within limits"), (~ok, "rate too high")):
        ax[1].scatter(tilt[s], np.degrees(rate[s]), s=12, label=name)
    ax[1].axhline(np.degrees(MAX_RATE), color="k", ls="--", label="limit")
    ax[1].set(title="Final rate error", xlabel="Station tilt [deg]",
              ylabel="Rate [deg/s]")
    ax[1].legend()
    ax[2].scatter(tilt, torque / 1e3, s=12)
    ax[2].set(title="Torque to follow the port", xlabel="Station tilt [deg]",
              ylabel="Maximum torque [kNm]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(RESULTS / "phase2_montecarlo.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()