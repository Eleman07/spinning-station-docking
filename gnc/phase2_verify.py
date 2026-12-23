"""Phase 2: can the shuttle copy the station attitude at 68 rpm?"""
import matplotlib.pyplot as plt
import numpy as np
from attitude_control import lqr_gain
from attitude_sim import simulate
from params import ARM, DT_CTRL, G0, ISP, MAX_ANGLE, MAX_RATE, RESULTS

K, poles = lqr_gain()
print("gains (integral, angle, rate):", np.round(K, 2))
print("closed loop poles [rad/s]:", np.round(np.log(poles) / DT_CTRL, 2))
assert np.all(np.abs(poles) < 1)

cases = {
    "no tilt": simulate(0.0),
    "1 deg tilt, mean axis": simulate(np.radians(1), follow=False),
    "1 deg tilt, follow port": simulate(np.radians(1)),
}
for name, r in cases.items():
    end = r["t"] >= r["t"][-1] - 10                   # last 10 seconds
    angle = np.degrees(r["angle"][end].max())
    rate = np.degrees(r["rate"][end].max())
    torque = np.abs(r["torque"])
    prop = torque.sum() * DT_CTRL / (ARM * ISP * G0)
    print(f"{name:24s} angle={angle:.4f} deg  rate={rate:.3f} deg/s  "
          f"final torque={torque[end].max()/1e3:.1f} kNm  "
          f"propellant={prop:.0f} kg")
    assert angle < np.degrees(MAX_ANGLE)

fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for name, r in cases.items():
    t = r["t"]
    ax[0, 0].plot(t, np.degrees(r["rate"][:, 0]) / 6, label=name)
    ax[0, 1].semilogy(t, np.degrees(r["angle"][:, 0]) + 1e-6, label=name)
    ax[1, 0].semilogy(t, np.degrees(r["rate"][:, 0]) + 1e-6, label=name)
r = cases["1 deg tilt, follow port"]
for i, axis in enumerate("xyz"):
    ax[1, 1].plot(r["t"], r["torque"][:, 0, i] / 1e3, label=axis, lw=0.9)
ax[0, 1].axhline(np.degrees(MAX_ANGLE), color="k", ls="--", label="limit")
ax[1, 0].axhline(np.degrees(MAX_RATE), color="k", ls="--", label="limit")
ax[0, 0].set(title="Spin-up", ylabel="Relative rate [rpm]")
ax[0, 1].set(title="Attitude error to the port", ylabel="Angle [deg]")
ax[1, 0].set(title="Rate error to the port", ylabel="Rate [deg/s]")
ax[1, 1].set(title="Torque, 1 deg tilt, follow port", ylabel="Torque [kNm]")
for a in ax.flat:
    a.set_xlabel("Time [s]")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.savefig(RESULTS / "phase2_verify.png", dpi=200)
plt.show()