"""Phase 4: camera, delay, EKF. The controller only sees the estimate."""
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
import numpy as np
from docking_sim import nominal, simulate
from params import CAMERA_DELAY, MAX_ANGLE, OMEGA, RESULTS
from station_model import PETALS

TILT, ECC = np.radians(0.05), 0.005


def job(predict):
    r = simulate(nominal(tilt=TILT, ecc=ECC), predict=predict, record=True)
    r.pop("station")
    return r


def apparent_rate(fps, omega=OMEGA, petals=PETALS):
    """Rate seen by a camera when the petals all look the same [deg/s]."""
    sector = 360 / petals
    step = np.degrees(omega) / fps
    return ((step + sector / 2) % sector - sector / 2) * fps


def main():
    with ProcessPoolExecutor(2) as pool:
        good, bad = pool.map(job, (True, False))
    for name, r in (("with prediction", good), ("no prediction", bad)):
        print(f"{name:16s} {r['cause'][0]:8s} lateral="
              f"{1000*r['lateral'][0]:.1f} mm  angle="
              f"{np.degrees(r['angle'][0]):.3f} deg  rate="
              f"{np.degrees(r['rate'][0]):.3f} deg/s  propellant="
              f"{r['propellant'][0]:.0f} kg")
    print(f"expected error without prediction: "
          f"{np.degrees(OMEGA * CAMERA_DELAY):.1f} deg")
    for fps in (24, 30, 50, 60):
        print(f"{fps} fps: real 408.0, apparent {apparent_rate(fps):.0f} deg/s")
    assert good["success"][0] and not bad["success"][0]

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for name, r in (("with prediction", good), ("no prediction", bad)):
        L = r["log"]
        s = L["t"] < r["time"][0]                    # until contact
        ax[0, 0].semilogy(L["t"][s], np.degrees(L["angle"][s, 0]), label=name)
    ax[0, 0].axhline(np.degrees(MAX_ANGLE), color="k", ls="--", label="limit")
    ax[0, 0].set(title="Attitude error to the port", ylabel="[deg]",
                 xlabel="Time [s]")
    L = good["log"]
    ax[0, 1].semilogy(L["t"], np.degrees(L["est_error"][:, 0]),
                      label="attitude [deg]", lw=.8)
    ax[0, 1].semilogy(L["t"], np.degrees(L["est_rate_error"][:, 0]),
                      label="rate [deg/s]", lw=.8)
    ax[0, 1].set(title="Predicted station state error", xlabel="Time [s]")
    s = L["phase"][:, 0] == 4
    ax[1, 0].plot(L["gap"][s, 0], 1000 * L["lateral"][s, 0])
    ax[1, 0].axhline(50, color="k", ls="--", label="limit")
    ax[1, 0].set(title="Final meter", xlabel="Gap [m]",
                 ylabel="Lateral error [mm]")
    ax[1, 0].invert_xaxis()
    fps = np.linspace(12, 120, 2000)
    ax[1, 1].plot(fps, apparent_rate(fps), ".", ms=2, label="apparent")
    ax[1, 1].axhline(np.degrees(OMEGA), color="k", ls="--", label="real")
    ax[1, 1].set(title=f"Wheel illusion, {PETALS} identical petals",
                 xlabel="Camera frames per second", ylabel="Rate [deg/s]")
    for a in ax.flat:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.savefig(RESULTS / "phase4_verify.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
