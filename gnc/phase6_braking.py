"""Phase 6: after docking, can the tug stop the station?"""
import matplotlib.pyplot as plt
import numpy as np
from params import (ARM, G0, H_HATCH, H_PORT, ISP, J_SHUTTLE, JT, JZ,
                    M_SHUTTLE, M_STATION, OMEGA, PROP_RESERVE, R_STATION,
                    RESULTS, TAU_MAX)


def brake(Jz=JZ, arm=ARM, isp=ISP, torque=TAU_MAX, omega=OMEGA,
          m_prop=np.inf, steps=4000):
    """Spin-down with constant torque. Tug inertia shrinks with its mass.
    Returns propellant [kg], time [s] and final rate [rad/s]."""
    c = isp * G0
    full = Jz * omega / (arm * c)
    dm = min(full * 1.05, m_prop) / steps
    w, used = omega, 0.0
    while w > 0 and used < m_prop - 1e-9:
        mass_left = max(1 - used / M_SHUTTLE, 0.3)    # dry mass: 30 %
        J = Jz + J_SHUTTLE[2] * mass_left
        w -= dm * arm * c / J                         # impulse / inertia
        used += dm
    return used, used * c * arm / torque, max(w, 0.0)


def main():
    # combined body: is the spin still stable?
    m, M, d = M_SHUTTLE, M_STATION, H_PORT + H_HATCH
    reduced = m * M / (m + M)
    Jz = JZ + J_SHUTTLE[2]
    Jt = JT + J_SHUTTLE[:2].max() + reduced * d**2
    print(f"after docking Jz/Jt = {Jz/Jt:.3f} (above 1: stable spin)")
    assert Jz > Jt
    print(f"center of mass moves {m*d/(m+M):.2f} m along the axis")

    # check against the closed form without mass loss
    ideal = JZ * OMEGA / (ARM * ISP * G0)
    for name, arm in (("tug thrusters, 5 m", ARM), ("rim, 32 m", R_STATION)):
        used, time, _ = brake(arm=arm)
        print(f"{name:20s} propellant {used/1e3:6.1f} t   time "
              f"{time/3600:.1f} h at {TAU_MAX/1e3:.0f} kN m")
    assert abs(brake()[0] / ideal - 1) < 0.01
    _, _, w = brake(m_prop=PROP_RESERVE)
    drop = (OMEGA - w) * 60 / (2 * np.pi)
    print(f"with the {PROP_RESERVE/1e3:.0f} t reserve: {drop:.2f} rpm less")

    # uncertain assumptions
    rng = np.random.default_rng(68)
    n = 2000
    scale = np.exp(rng.uniform(np.log(.5), np.log(2), n))
    isp = rng.uniform(220, 450, n)
    arm = rng.uniform(ARM, R_STATION, n)
    prop = (JZ * scale + J_SHUTTLE[2]) * OMEGA / (arm * isp * G0)
    fits = prop < M_SHUTTLE
    print(f"2000 random assumptions: propellant below the tug mass in "
          f"{fits.mean():.1%}, median {np.median(prop)/1e3:.0f} t")
    need = JZ * OMEGA / (ISP * G0 * PROP_RESERVE)
    print(f"arm needed to stop with the reserve: {need:.0f} m")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    arms = np.linspace(3, 60, 200)
    for k in (0.5, 1, 2):
        ax[0].plot(arms, k * JZ * OMEGA / (arms * ISP * G0) / 1e3,
                   label=f"station mass x{k}")
    ax[0].axhline(M_SHUTTLE / 1e3, color="k", ls="--", label="whole tug mass")
    ax[0].set(title="Propellant to stop the station", yscale="log",
              xlabel="Thruster arm [m]", ylabel="[t]")
    ax[0].legend(fontsize=8)
    burn = np.linspace(0, 100, 60)
    rpm = [brake(m_prop=max(b, .01) * 1e3, steps=400)[2] * 60 / (2 * np.pi)
           for b in burn]
    ax[1].plot(burn, rpm)
    ax[1].axvline(PROP_RESERVE / 1e3, color="k", ls="--", label="reserve")
    ax[1].axvline(M_SHUTTLE / 1e3, color="r", ls="--", label="whole tug mass")
    ax[1].set(title="Spin left, 5 m arm", xlabel="Propellant burned [t]",
              ylabel="Station spin [rpm]")
    ax[1].legend(fontsize=8)
    ax[2].hist(prop / 1e3, np.logspace(0.3, 2.5, 40))
    ax[2].axvline(M_SHUTTLE / 1e3, color="r", ls="--", label="whole tug mass")
    ax[2].set(title="2000 random assumptions", xscale="log",
              xlabel="Propellant [t]", ylabel="Number of cases")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=.3)
    fig.savefig(RESULTS / "phase6_braking.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
