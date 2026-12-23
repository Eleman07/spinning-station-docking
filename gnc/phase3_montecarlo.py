"""Phase 3: 500 approaches from random initial conditions, true state."""
import matplotlib.pyplot as plt
import numpy as np
from campaign import dispersed, run, summary
from params import RESULTS


def main():
    case = dispersed(500, only="initial")
    r = run(case, nav="true")
    summary("Phase 3, ideal navigation", r)
    ok = r["success"].astype(bool)
    tilt = np.degrees(case["tilt"])
    np.savez(RESULTS / "phase3_montecarlo.npz", tilt=tilt, ecc=case["ecc"],
             **{k: v for k, v in r.items() if k != "cause"},
             cause=r["cause"].astype(str))
    print(f"largest tilt docked: {tilt[ok].max():.3f} deg, "
          f"smallest tilt failed: {tilt[~ok].min() if (~ok).any() else 0:.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    ax[0].hist(1000 * r["lateral"][ok], 30)
    ax[0].set(title="Lateral error at contact", xlabel="[mm]",
              ylabel="Number of runs")
    ax[1].hist(r["propellant"][ok], 30)
    ax[1].set(title="Propellant to dock", xlabel="[kg]",
              ylabel="Number of runs")
    for s, name in ((ok, "docked"), (~ok, "aborted")):
        ax[2].scatter(tilt[s], 100 * case["ecc"][s], s=12, label=name)
    ax[2].set(title="What decides the outcome", xlabel="Station tilt [deg]",
              ylabel="Port eccentricity [cm]")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.savefig(RESULTS / "phase3_montecarlo.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
