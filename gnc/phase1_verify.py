"""Phase 1: does the free station conserve energy and angular momentum?"""
import matplotlib.pyplot as plt
import numpy as np
import quaternions as qt
import rigid_body as rb
from params import H_PORT, J_STATION as J, M_SHUTTLE, OMEGA, RESULTS

DURATION, DT = 60.0, 0.01


def errors(x):
    E, H = rb.energy(x, J), rb.angular_momentum(x, J)
    eE = np.abs(E / E[0] - 1)
    eH = np.linalg.norm(H - H[0], axis=-1) / np.linalg.norm(H[0])
    return eE, eH


def turns(x):
    phase = np.unwrap(2 * np.arctan2(x[:, 3], x[:, 0]), period=2 * np.pi)
    return (phase[-1] - phase[0]) / (2 * np.pi)


# 1. Pure spin: 68 turns in 60 s
x0 = rb.initial_state(OMEGA)
for dt in (DT, DT / 2):
    _, x = rb.simulate(x0, J, DURATION, dt)
    eE, eH = errors(x)
    print(f"dt={dt:.3f} s  turns={turns(x):.7f}  "
          f"E error={eE.max():.1e}  H error={eH.max():.1e}")
    assert abs(turns(x) - 68) < 1e-3 and eE.max() < 1e-6 and eH.max() < 1e-6

# 2. Spin axis tilted by 1 degree
x0 = rb.initial_state(OMEGA, np.radians(1))
t, x = rb.simulate(x0, J, DURATION, DT)
eE, eH = errors(x)
print(f"1 deg tilt  E error={eE.max():.1e}  H error={eH.max():.1e}")
assert eE.max() < 1e-6 and eH.max() < 1e-6

# Port displacement from the mean axis (direction of H)
h = rb.angular_momentum(x0, J)
h /= np.linalg.norm(h)
p = qt.rotate(x[:, :4], np.array([0, 0, H_PORT]))
lateral = p - (p @ h)[:, None] * h
radius = np.linalg.norm(lateral, axis=1)
rate = np.linalg.norm(rb.angular_momentum(x0, J)) / J[0]
force = M_SHUTTLE * rate**2 * radius.mean()
print(f"port: circle of radius {100*radius.mean():.2f} cm, "
      f"{rate*60/(2*np.pi):.1f} rpm, force {force/1e3:.0f} kN")

# 3. Convergence order, against the exact solution
steps = np.array([0.04, 0.02, 0.01, 0.005])
err = []
for dt in steps:
    tt, xx = rb.simulate(x0, J, DURATION, dt)
    err.append(qt.angle_between(rb.exact_solution(tt[-1], x0, J), xx[-1, :4]))
err = np.degrees(err)
order = np.polyfit(np.log(steps), np.log(err), 1)[0]
print(f"final error at dt={DT}: {err[2]:.2e} deg   order={order:.2f}")
assert 3.7 < order < 4.3

# 4. Plots
fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
a = ax[0, 0]
a.semilogy(t, np.maximum(eE, 1e-17), label="energy")
a.semilogy(t, np.maximum(eH, 1e-17), label="angular momentum")
a.set(title="Conservation laws", xlabel="Time [s]", ylabel="Relative error")
a.legend()
a = ax[0, 1]
n = t <= 2
a.plot(t[n], np.degrees(x[n, 4]), label="ωx")
a.plot(t[n], np.degrees(x[n, 5]), label="ωy")
a.set(title="Wobble in body axes", xlabel="Time [s]",
      ylabel="Angular rate [deg/s]")
a.legend()
a = ax[1, 0]
a.plot(100 * p[n, 0], 100 * p[n, 1])
a.plot(100 * H_PORT * h[0], 100 * H_PORT * h[1], "k+", ms=12,
       label="mean axis")
a.set(title="Port path, 1 deg tilt", xlabel="x [cm]", ylabel="y [cm]",
      aspect="equal")
a.legend(loc="upper right")
a = ax[1, 1]
a.loglog(steps, err, "o-", label="RK4")
a.loglog(steps, err[0] * (steps / steps[0])**4, "k--", label="4th order")
a.set(title="Convergence", xlabel="Step [s]", ylabel="Final error [deg]")
a.legend()
for a in ax.flat:
    a.grid(alpha=0.3)
fig.savefig(RESULTS / "phase1_verify.png", dpi=200)
plt.show()