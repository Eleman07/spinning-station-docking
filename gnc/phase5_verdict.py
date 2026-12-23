"""Phase 5: 500 dockings with every error active, two sweeps, four verdicts.
  python phase5_verdict.py          run everything (several minutes)
  python phase5_verdict.py --plot   reuse the saved results"""
import json
import sys
import matplotlib.pyplot as plt
import numpy as np
from campaign import dispersed, run, summary, wilson
from params import (G0, H_HATCH, H_PORT, J_SHUTTLE, M_SHUTTLE, OMEGA,
                    PROP_RESERVE, R_STATION, RESULTS)

FILE = RESULTS / "phase5.npz"
RPM_LIST = np.array([5, 20, 35, 50, 60, 68, 75, 85, 100])
TILT_LIST = np.array([0, .04, .08, .10, .12, .15, .20, .30])     # [deg]
PER_POINT = 50
RUNS = 500
CREW_LIMIT = 5.0                      # [g]
SEATS = {"seat 0.5 m from the axis": 0.5, "seat 1 m from the axis": 1.0,
         "cabin windows, 3.8 m": 3.8}
# IDSS IDD Rev. F, table 3.3.2.1-1, "Mated ISS" column: design limit loads
SHEAR_LIMIT, BENDING_LIMIT = 16.7e3, 68.7e3
IDSS = dict(lateral=0.10, angle=np.radians(4.0), rate=np.radians(0.20))
RHO_AL, STRESS_LIMIT = 2700.0, 260e6  # assumed allowable, aluminum alloy


def port_loads(case):
    """Loads at the port when the tug turns rigidly with the station."""
    w, tilt, k = case["omega"], case["tilt"], case["k"]
    wx, wz = w * np.sin(tilt), w * np.cos(tilt)
    # worst case: eccentricity and wobble add up
    arm = H_PORT + H_HATCH
    shear = M_SHUTTLE * (wz**2 * case["ecc"] + (1 + k) * wx * wz * arm)
    Jx, Jy, Jz = J_SHUTTLE
    gyro = np.maximum(abs(Jz - Jy) + k * Jx, abs(Jx - Jz) + k * Jy) * wx * wz
    return shear, gyro + shear * H_HATCH


def compute():
    main_case = dispersed(RUNS)
    shear, bending = port_loads(main_case)
    main = run(main_case)
    rpm_case = {k: np.concatenate(v) for k, v in _merge(
        [dispersed(PER_POINT, seed=200 + i, omega=r * 2 * np.pi / 60)
         for i, r in enumerate(RPM_LIST)]).items()}
    tilt_case = {k: np.concatenate(v) for k, v in _merge(
        [dispersed(PER_POINT, seed=300 + i, tilt=np.radians(a))
         for i, a in enumerate(TILT_LIST)]).items()}
    rpm, tilt = run(rpm_case), run(tilt_case)
    data = dict(tilt=main_case["tilt"], ecc=main_case["ecc"], shear=shear,
                bending=bending, rpm_success=rpm["success"],
                rpm_cause=rpm["cause"].astype(str),
                tilt_success=tilt["success"],
                tilt_cause=tilt["cause"].astype(str))
    data.update({"mc_" + k: (v.astype(str) if k == "cause" else v)
                 for k, v in main.items()})
    np.savez(FILE, **data)


def _merge(cases):
    return {k: [c[k] for c in cases] for k in cases[0]}


def verdicts(d):
    ok = d["mc_success"].astype(bool)
    n = len(ok)
    low, high = wilson(ok.sum(), n)
    report = {"control": dict(success=ok.mean(), low=low, high=high)}
    causes, counts = np.unique(d["mc_cause"], return_counts=True)
    report["control"]["causes"] = {str(c): int(k)
                                   for c, k in zip(causes, counts)}
    idss = np.ones(n, bool)
    for key, limit in IDSS.items():
        idss &= d["mc_" + key] <= limit
    report["control"]["idss"] = float((idss & ok).mean())
    for key, scale in (("lateral", 1000), ("angle", 57.29578),
                       ("rate", 57.29578), ("closing", 100)):
        v = d["mc_" + key][ok] * scale
        report["control"][key] = [float(np.median(v)),
                                  float(np.percentile(v, 95))]
    report["crew"] = {name: OMEGA**2 * r / G0 for name, r in SEATS.items()}
    report["crew"]["largest radius"] = CREW_LIMIT * G0 / OMEGA**2
    report["crew"]["spin time"] = float(np.median(d["mc_spin_time"][ok]))
    prop = d["mc_propellant"][ok]
    report["propellant"] = dict(median=float(np.median(prop)),
                                p95=float(np.percentile(prop, 95)),
                                max=float(prop.max()),
                                fits=float((prop < PROP_RESERVE).mean()))
    hoop = RHO_AL * (OMEGA * R_STATION)**2
    fine = (d["shear"] < SHEAR_LIMIT) & (d["bending"] < BENDING_LIMIT)
    report["structure"] = dict(
        hoop=hoop / 1e6, load_factor=STRESS_LIMIT / hoop,
        port_ok=float(fine[ok].mean()),
        shear=[float(np.median(d["shear"][ok]) / 1e3),
               float(np.percentile(d["shear"][ok], 95) / 1e3)],
        bending=[float(np.median(d["bending"][ok]) / 1e3),
                 float(np.percentile(d["bending"][ok], 95) / 1e3)])
    return report


def curve(ax, x, success, xlabel, title):
    s = success.reshape(len(x), -1)
    p = s.mean(1)
    bars = np.array([wilson(k, s.shape[1]) for k in s.sum(1)]).T
    ax.errorbar(x, 100 * p, 100 * np.abs(bars - p), fmt="o-", capsize=3)
    ax.set(title=title, xlabel=xlabel, ylabel="Success [%]", ylim=(-5, 105))


def main():
    if "--plot" not in sys.argv:
        compute()
    d = dict(np.load(FILE))
    v = verdicts(d)
    print(json.dumps(v, indent=2, default=float))
    (RESULTS / "verdicts.json").write_text(json.dumps(v, indent=2,
                                                      default=float))
    summary("Phase 5", dict(success=d["mc_success"], cause=d["mc_cause"]))
    for x, key in ((RPM_LIST, "rpm"), (TILT_LIST, "tilt")):
        s = d[key + "_success"].reshape(len(x), -1).mean(1)
        print(key, dict(zip(x.tolist(), s.round(2).tolist())))

    ok = d["mc_success"].astype(bool)
    fig, ax = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    curve(ax[0, 0], RPM_LIST, d["rpm_success"], "Station spin [rpm]",
          "Success against spin rate")
    ax[0, 0].axvline(68, color="k", ls="--", lw=.8)
    curve(ax[0, 1], TILT_LIST, d["tilt_success"], "Station tilt [deg]",
          "Success against tilt, 68 rpm")
    tilt = np.degrees(d["tilt"])
    for s, name in ((ok, "docked"), (~ok, "failed")):
        ax[0, 2].scatter(tilt[s], 100 * d["ecc"][s], s=12, label=name)
    ax[0, 2].set(title="500 dockings with all errors",
                 xlabel="Station tilt [deg]", ylabel="Port eccentricity [cm]")
    ax[0, 2].legend()
    r = np.linspace(0, 4.5, 50)
    ax[1, 0].plot(r, OMEGA**2 * r / G0)
    ax[1, 0].axhline(CREW_LIMIT, color="k", ls="--", label="5 g limit")
    for name, x in SEATS.items():
        ax[1, 0].plot(x, OMEGA**2 * x / G0, "o", label=name)
    ax[1, 0].set(title="Crew", xlabel="Distance from the axis [m]",
                 ylabel="Load [g]")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].hist(d["mc_propellant"][ok], 30)
    ax[1, 1].axvline(PROP_RESERVE, color="k", ls="--", label="reserve")
    ax[1, 1].set(title="Propellant to dock", xlabel="[kg]",
                 ylabel="Number of runs")
    ax[1, 1].legend()
    ax[1, 2].scatter(d["shear"][ok] / 1e3, d["bending"][ok] / 1e3, s=12)
    ax[1, 2].axvline(SHEAR_LIMIT / 1e3, color="k", ls="--", label="IDSS limit")
    ax[1, 2].axhline(BENDING_LIMIT / 1e3, color="k", ls="--")
    ax[1, 2].set(title="Port loads after docking", xlabel="Shear [kN]",
                 ylabel="Bending [kNm]")
    ax[1, 2].legend()
    for a in ax.flat:
        a.grid(alpha=.3)
    fig.savefig(RESULTS / "phase5_verdict.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
