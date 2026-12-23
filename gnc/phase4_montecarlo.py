"""Phase 4: 500 dockings with sensor errors, plus a delay knowledge sweep."""
import matplotlib.pyplot as plt
import numpy as np
from campaign import dispersed, run, summary
from params import RESULTS

DELAY_ERRORS = np.array([0, 2, 4, 6, 8]) * 1e-3       # [s]


def main():
    case = dispersed(500, only="sensors")
    r = run(case)
    summary("Phase 4, sensor errors", r)
    ok = r["success"].astype(bool)
    sweep = dispersed(125, seed=5, tilt=0.0, only="sensors")
    sweep["delay_error"] = np.repeat(DELAY_ERRORS, 25)
    s = run(sweep)
    good = s["success"].reshape(5, 25).mean(1)
    angle = np.degrees(s["angle"].astype(float)).reshape(5, 25)
    for d, g, a in zip(DELAY_ERRORS, good, angle):
        print(f"delay known within {1000*d:.0f} ms: success {g:.0%}, "
              f"median angle {np.nanmedian(a):.2f} deg")
    np.savez(RESULTS / "phase4_montecarlo.npz", success=ok,
             lateral=r["lateral"], angle=r["angle"], rate=r["rate"],
             delay=DELAY_ERRORS, delay_success=good, delay_angle=angle)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    ax[0].hist(1000 * r["lateral"][np.isfinite(r["lateral"])], 30)
    ax[0].set(title="Lateral error at contact", xlabel="[mm]",
              ylabel="Number of runs")
    ax[1].hist(np.degrees(r["angle"][np.isfinite(r["angle"])]), 30)
    ax[1].set(title="Angular error at contact", xlabel="[deg]",
              ylabel="Number of runs")
    ax[2].plot(1000 * DELAY_ERRORS, np.nanmedian(angle, axis=1), "o-")
    ax[2].axhline(2, color="k", ls="--", label="limit")
    ax[2].set(title="Cost of not knowing the delay",
              xlabel="Delay error [ms]", ylabel="Median angle [deg]")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.savefig(RESULTS / "phase4_montecarlo.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
