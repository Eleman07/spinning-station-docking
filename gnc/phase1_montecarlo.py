"""Phase 1: 500 different stations, integrated all together."""
import matplotlib.pyplot as plt
import numpy as np
import quaternions as qt
import rigid_body as rb
from params import H_PORT, JZ, M_SHUTTLE, OMEGA, RESULTS

N, DURATION, DT = 500, 60.0, 0.01
rng = np.random.default_rng(68)                       # repeatable

# Uncertain parameters
scale = np.exp(rng.uniform(np.log(0.5), np.log(2), N))  # mass: half to double
shape = rng.uniform(1.5, 1.95, N)                     # Jz / Jt (ring = 2)
asym = rng.uniform(-0.05, 0.05, N)                    # Jx differs from Jy
tilt = np.radians(np.abs(rng.normal(0, 1, N)))        # 1 sigma = 1 deg
height = H_PORT * rng.uniform(0.5, 1.5, N)
ecc = rng.uniform(0, 0.05, N)                         # port off axis [m]
phase = rng.uniform(0, 2 * np.pi, N)

Jz = JZ * scale
Jt = Jz / shape
J = np.stack([Jt * (1 + asym), Jt * (1 - asym), Jz], axis=-1)
x = np.zeros((N, 7))
x[:, 0] = 1
x[:, 4] = OMEGA * np.sin(tilt)
x[:, 6] = OMEGA * np.cos(tilt)
r = np.stack([ecc * np.cos(phase), ecc * np.sin(phase), height], axis=-1)

E0, H0 = rb.energy(x, J), rb.angular_momentum(x, J)
H_norm = np.linalg.norm(H0, axis=-1)
h = H0 / H_norm[:, None]
err_E, err_H = np.zeros(N), np.zeros(N)
radius, acc = np.zeros(N), np.zeros(N)

for _ in range(round(DURATION / DT)):
    x = rb.rk4_step(x, J, DT)
    q, w = x[:, :4], x[:, 4:]
    err_E = np.maximum(err_E, np.abs(rb.energy(x, J) / E0 - 1))
    dH = np.linalg.norm(rb.angular_momentum(x, J) - H0, axis=-1)
    err_H = np.maximum(err_H, dH / H_norm)
    # lateral position and acceleration of the port
    p = qt.rotate(q, r)
    p -= np.sum(p * h, axis=-1, keepdims=True) * h
    w_dot = -np.cross(w, J * w) / J
    a = np.cross(w_dot, r) + np.cross(w, np.cross(w, r))
    a = qt.rotate(q, a)
    a -= np.sum(a * h, axis=-1, keepdims=True) * h
    radius = np.maximum(radius, np.linalg.norm(p, axis=-1))
    acc = np.maximum(acc, np.linalg.norm(a, axis=-1))

force = M_SHUTTLE * acc / 1e3                         # [kN]
ok = (err_E < 1e-6) & (err_H < 1e-6)
print(f"conservation satisfied: {ok.sum()}/{N}")
print(f"maximum error: E={err_E.max():.1e}  H={err_H.max():.1e}")
for name, v, u in (("radius", 100 * radius, "cm"), ("force", force, "kN")):
    m, p95 = np.percentile(v, [50, 95])
    print(f"{name}: median {m:.1f} {u}, 95th percentile {p95:.1f} {u}")
assert ok.all()

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
ax[0].hist(np.log10(err_E), 30, alpha=0.7, label="energy")
ax[0].hist(np.log10(err_H), 30, alpha=0.7, label="angular momentum")
ax[0].axvline(-6, color="k", ls="--", label="threshold")
ax[0].set(title="Numerical error", xlabel="log10 relative error",
          ylabel="Number of runs")
ax[0].legend()
ax[1].hist(100 * radius, 30)
ax[1].set(title="Port excursion", xlabel="Maximum radius [cm]",
          ylabel="Number of runs")
s = ax[2].scatter(np.degrees(tilt), force, c=height, s=14)
fig.colorbar(s, label="Port height [m]")
ax[2].set(title="Force needed to follow the port", xlabel="Tilt [deg]",
          ylabel="Maximum force [kN]")
for a in ax:
    a.grid(alpha=0.3)
fig.savefig(RESULTS / "phase1_montecarlo.png", dpi=200)
plt.show()