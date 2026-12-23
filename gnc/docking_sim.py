"""Complete 6-DOF docking simulation for N shuttles at the same time.

Truth: exact free station + rigid shuttle with thruster lag and saturation.
On board: camera, EKF, prediction, guidance phases, LQR attitude, MPC position."""
import numpy as np
import quaternions as qt
from attitude_control import AttitudeController
from attitude_sim import rk4_step
from guidance import motion, smoothstep
from mpc import DT_MPC, MPC
from navigation import (SIGMA_ATT, SIGMA_POS, SIGMA_POS_RANGE, Spinner,
                        StationFilter)
from params import (ARM, CAMERA_DELAY, DT_CTRL, F_MAX, G0, GATE_GAP, H_HATCH,
                    H_PORT, HOLD_GAP, ISP, J_SHUTTLE, M_SHUTTLE, MAX_ANGLE,
                    MAX_LATERAL, MAX_RATE, OMEGA, T_BLEND, T_SPINUP, TAU_MAX,
                    TAU_THR, V_CONTACT, V_CONTACT_RANGE, V_MAX)

PHASES = ("Observe", "Align", "Synchronize", "Approach", "Final", "Docked",
          "Abort")
OBSERVE, ALIGN, SYNC, APPROACH, FINAL, DOCKED, ABORT = range(7)
STACK = H_PORT + H_HATCH              # center to center distance at contact
SUBSTEPS = 2
EZ = np.array([0.0, 0.0, 1.0])


def norm(v):
    return np.linalg.norm(v, axis=-1)


def nominal(n=1, omega=OMEGA, tilt=0.0, ecc=0.0):
    """Default case; every entry can be replaced by an array of samples."""
    full = lambda v: np.broadcast_to(np.asarray(v, float), n).copy()
    return dict(
        omega=full(omega), tilt=full(tilt), k=full(0.95),
        ecc=full(ecc), ecc_phase=full(0.7),
        position=np.tile([9.0, -6.0, 30.0], (n, 1)), velocity=np.zeros((n, 3)),
        attitude_error=np.zeros((n, 3)), rate_error=np.zeros((n, 3)),
        roll0=full(0.4), J=np.tile(np.diag(J_SHUTTLE), (n, 1, 1)),
        mass=full(M_SHUTTLE), com_offset=np.zeros((n, 3)),
        delay_error=full(0.0), camera_bias=np.zeros((n, 3)),
        accel_bias=np.zeros((n, 3)))


def simulate(case, nav="ekf", predict=True, position="mpc", t_end=260.0,
             record=False, seed=0, noise=1.0, f_max=F_MAX, tau_max=TAU_MAX):
    c, n, dt = case, len(case["omega"]), DT_CTRL
    rng = np.random.default_rng(seed)
    ideal = nav == "true"
    lead = dt / 2 + TAU_THR                          # when a command acts

    # ---- truth
    w0 = np.stack([c["omega"] * np.sin(c["tilt"]), 0 * c["omega"],
                   c["omega"] * np.cos(c["tilt"])], axis=-1)
    q_id = np.tile([1.0, 0, 0, 0], (n, 1))
    station = Spinner(q_id, w0, c["k"])
    port = np.stack([c["ecc"] * np.cos(c["ecc_phase"]),
                     c["ecc"] * np.sin(c["ecc_phase"]),
                     np.full(n, H_PORT)], axis=-1)
    q0 = qt.multiply(qt.from_axis_angle(EZ, c["roll0"]),
                     qt.from_rotvec(c["attitude_error"]))
    x = np.concatenate([q0, c["rate_error"]], axis=-1)
    p, v = c["position"].copy(), c["velocity"].copy()
    J, J_inv = c["J"], np.linalg.inv(c["J"])
    force, torque = np.zeros((n, 3)), np.zeros((n, 3))
    drift_p, drift_v = np.zeros((n, 3)), np.zeros((n, 3))

    # ---- on board
    att = AttitudeController(n)
    mpc = MPC(3 * n)
    u = np.zeros((n, 3))
    phase = np.zeros(n, int)
    t_phase = np.zeros(n)
    good_time = np.zeros(n)
    gap_ref, gap_rate = np.full(n, HOLD_GAP), np.zeros(n)
    q_hold, T, t_sync = q0.copy(), np.ones(n), np.full(n, 1e9)
    offset0 = p.copy()
    ekf, first = None, None
    past = []                                        # shuttle history (truth)

    # ---- results
    active = np.ones(n, bool)
    out = dict(success=np.zeros(n, bool), cause=np.full(n, "timeout", object),
               time=np.full(n, np.nan), lateral=np.full(n, np.nan),
               angle=np.full(n, np.nan), closing=np.full(n, np.nan),
               rate=np.full(n, np.nan), propellant=np.zeros(n),
               spin_time=np.zeros(n), peak_force=np.zeros(n))
    gate_fail = np.zeros((n, 3))
    log = []

    for step in range(round(t_end / dt)):
        t = step * dt
        q, w = x[:, :4], x[:, 4:]
        nav_p, nav_v = p + drift_p, v + drift_v

        # ================= navigation
        if ideal:
            est = station
            center, center_v, e = np.zeros((n, 3)), np.zeros((n, 3)), port[:, :2]
            q_m, w_m, t_est, ready = q, w, t, True
            nav_p, nav_v = p, v
        else:
            q_m = qt.multiply(q, qt.from_rotvec(
                noise * np.radians(0.01) * rng.normal(size=(n, 3))))
            w_m = w + noise * np.radians(0.01) * rng.normal(size=(n, 3))
            past.append((p, nav_p, q))
            back = CAMERA_DELAY + c["delay_error"]   # true age of the picture
            assumed = CAMERA_DELAY if predict else 0.0
            if step > 5:
                def at(age, i):
                    a = np.broadcast_to(age / dt, n)
                    j = np.floor(a).astype(int)
                    f = (a - j)[:, None]
                    hist = np.stack([h[i] for h in past[-7:]])
                    m = np.arange(n)
                    return (1 - f) * hist[-1 - j, m] + f * hist[-2 - j, m]
                p_old, q_old = at(back, 0), past[-3][2]
                q_st = station.attitude(t - back)
                r = qt.rotate(q_st, port) - p_old
                distance = norm(r + qt.rotate(q_old, H_HATCH * EZ))
                sigma = SIGMA_POS + SIGMA_POS_RANGE * distance
                tilt_b = qt.rotate(q_old, noise * c["camera_bias"])
                q_meas = qt.multiply(qt.multiply(qt.from_rotvec(tilt_b), q_st),
                                     qt.from_rotvec(noise * SIGMA_ATT
                                                    * rng.normal(size=(n, 3))))
                p_meas = (at(np.full(n, assumed), 1) + r + qt.cross(tilt_b, r)
                          + noise * sigma[:, None] * rng.normal(size=(n, 3)))
                if first is None:
                    first = (step, q_meas)
                elif ekf is None and step - first[0] == 10:
                    guess = qt.to_rotvec(qt.multiply(
                        qt.conjugate(first[1]), q_meas)) / (10 * dt)
                    ekf = StationFilter(q_meas, guess, p_meas, H_PORT,
                                        2 * SIGMA_ATT / (10 * dt))
                elif ekf is not None:
                    ekf.predict(dt)
                    ekf.update(q_meas, p_meas, sigma)
                    past = past[-8:]
            ready = ekf is not None
            if ready:
                t_est = t - assumed
                est = Spinner(ekf.q, ekf.w, ekf.k, t_est)
                center, center_v, e = ekf.c, ekf.v, ekf.e

        # ================= guidance
        if ready:
            arm = np.concatenate([e, np.full((n, 1), H_PORT)], axis=-1)
            contact_arm = arm + H_HATCH * EZ         # shuttle center at contact
            lag_gain = est.mean_rate * T

            def q_ref(s):
                U = np.clip((s - t_sync) / T, 0, 1)
                lag = lag_gain * (0.5 - U + 2.5*U**4 - 3*U**5 + U**6)
                mean = est.mean_attitude(s)
                b = smoothstep((s - t_sync - T) / T_BLEND)[:, None]
                wobble = qt.to_rotvec(qt.multiply(qt.conjugate(mean),
                                                  est.attitude(s)))
                spinning = qt.multiply(qt.multiply(
                    mean, qt.from_axis_angle(EZ, lag)),
                    qt.from_rotvec(b * wobble))
                return np.where((phase >= SYNC)[:, None], spinning, q_hold)

            def p_ref(s):
                gap = gap_ref + gap_rate * (s - t)
                b = smoothstep((3 * GATE_GAP - gap) / (2 * GATE_GAP))
                b = (b * (phase >= APPROACH))[:, None]
                base = center + center_v * (s - t_est)
                path = est.axis * (STACK + gap)[:, None] + b * (
                    qt.rotate(est.attitude(s), contact_arm) - est.axis * STACK)
                return base + np.where((phase == OBSERVE)[:, None], offset0,
                                       path)

            qr, wr, _ = motion(q_ref, t)
            _, _, ar = motion(q_ref, t + lead)
            h = 2e-3
            pr, before, after = p_ref(t), p_ref(t - h), p_ref(t + h)
            vr = (after - before) / (2 * h)
            a_ff = (p_ref(t + lead + h) - 2 * p_ref(t + lead)
                    + p_ref(t + lead - h)) / h**2

            # estimated errors relative to the port
            q_now = est.attitude(t)
            hatch = nav_p - qt.rotate(q_m, H_HATCH * EZ)
            d = qt.rotate(qt.conjugate(q_now), hatch - center
                          - center_v * (t - t_est)) - arm
            est_lat, est_gap = norm(d[:, :2]), d[:, 2]
            est_ang = qt.angle_between(q_now, q_m)
            est_rate = norm(qt.rotate(q_m, w_m)
                            - qt.rotate(q_now, est.rate(t)))

            # ---- phase changes
            def go(mask, new):
                phase[mask], t_phase[mask], good_time[mask] = new, t, 0.0

            error = norm(nav_p - pr)
            speed = norm(nav_v - vr)
            if ideal:
                sure = np.full(n, t > 5.0)
            else:
                spread = np.sqrt(ekf.P[:, range(6), range(6)])
                sure = ((spread[:, :3].max(1) < np.radians(0.1))
                        & (spread[:, 3:].max(1) < np.radians(0.1)) & (t > 10))
            m = (phase == OBSERVE) & sure
            if m.any():
                go(m, ALIGN)
                z_now = qt.rotate(q_m, EZ)           # turn z onto the spin axis
                turn = qt.cross(z_now, est.axis)
                q_hold[m] = qt.multiply(qt.from_rotvec(turn), q_m)[m]
            m = (phase == ALIGN) & (error < 0.1) & (speed < 0.05) \
                & (t - t_phase > 3)
            if m.any():
                go(m, SYNC)
                rel = qt.multiply(qt.conjugate(est.mean_attitude(t)), q_hold)
                roll = np.mod(2 * np.arctan2(rel[:, 3], rel[:, 0]), 2 * np.pi)
                rate = est.mean_rate
                T_min = np.maximum(20.0, T_SPINUP * rate / 7.12)
                turns = np.ceil((rate * T_min / 2 - roll) / (2 * np.pi))
                T[m] = (2 * (roll + 2 * np.pi * turns) / rate)[m]
                t_sync[m] = t
            m = (phase == SYNC) & (t > t_sync + T + T_BLEND + 3)
            go(m, APPROACH)
            limits = np.stack([est_lat < 0.8 * MAX_LATERAL + 0.02 * est_gap,
                               est_ang < 0.8 * MAX_ANGLE,
                               est_rate < 0.8 * MAX_RATE], axis=-1)
            at_gate = (phase == APPROACH) & (gap_ref < GATE_GAP + 0.03)
            good_time = np.where(at_gate & limits.all(1), good_time + dt,
                                 np.where(at_gate, 0.0, good_time))
            t_phase = np.where((phase == APPROACH) & ~at_gate, t, t_phase)
            gate_fail += (at_gate & active)[:, None] * ~limits
            go((phase == APPROACH) & (good_time > 2.0), FINAL)
            lost = ((phase == APPROACH) & at_gate & (t - t_phase > 20)) | (
                (phase >= APPROACH) & (phase <= FINAL)
                & (est_lat > 0.3 + 0.25 * np.maximum(est_gap, 0))) | (
                (phase == FINAL) & ((est_ang > MAX_ANGLE)
                                    | (est_lat > 2 * MAX_LATERAL)))
            if (lost & active).any():
                for i in np.flatnonzero(lost & active):
                    names = ("lateral", "angle", "angular rate")
                    worst = (gate_fail[i].argmax() if gate_fail[i].any()
                             else (0 if est_lat[i] > MAX_LATERAL else 1))
                    out["cause"][i] = names[worst]
                go(lost, ABORT)
                out["time"][lost & active] = t
                active &= ~lost
            gap_rate = np.select(
                [phase == APPROACH, phase == FINAL, phase == ABORT],
                [-np.clip(0.2 * (gap_ref - GATE_GAP), 0, 0.5),
                 np.full(n, -V_CONTACT), np.full(n, 0.5)], 0.0)
            gap_ref = gap_ref + gap_rate * dt

            # ================= control
            torque_cmd = att.torque(q_m, w_m, qr, wr, ar, lead, tau_max)
            if step % round(DT_MPC / dt) == 0:
                state = np.stack([nav_p - pr, nav_v - vr], axis=-1)
                room = f_max / (np.sqrt(2) * M_SHUTTLE) * 0.95
                u_max = np.maximum(room - norm(a_ff), 0.05)
                if position == "mpc":
                    corridor = np.where(phase == APPROACH,
                                        0.2 + 0.25 * gap_ref, 1e3)
                    wide = np.stack([corridor, corridor,
                                     np.full(n, 1e3)], axis=-1)
                    u = mpc.solve(state.reshape(-1, 2), np.repeat(u_max, 3),
                                  np.full(3 * n, V_MAX),
                                  wide.reshape(-1)).reshape(n, 3)
                else:                                # plain LQR, only clipped
                    u = -state @ mpc.K
            q_act = qt.multiply(q_m, qt.from_rotvec(w_m * lead))
            force_cmd = M_SHUTTLE * qt.rotate(qt.conjugate(q_act), a_ff + u)
            force_cmd = np.clip(force_cmd, -f_max, f_max)
        else:
            torque_cmd = force_cmd = np.zeros((n, 3))
            est_lat = est_ang = np.full(n, np.nan)

        # ================= true errors at the port
        q_s = station.attitude(t)
        d = qt.rotate(qt.conjugate(q_s), p - qt.rotate(q, H_HATCH * EZ)) - port
        lateral, gap = norm(d[:, :2]), d[:, 2]
        angle = qt.angle_between(q_s, q)
        w_s = qt.rotate(q_s, station.rate(t))
        rate = norm(qt.rotate(q, w) - w_s)
        v_port = qt.cross(w_s, qt.rotate(q_s, port))
        v_hatch = v - qt.cross(qt.rotate(q, w), qt.rotate(q, H_HATCH * EZ))
        closing = -np.sum(qt.rotate(qt.conjugate(q_s), v_hatch - v_port
                                    - qt.cross(w_s, p - qt.rotate(
                                        q, H_HATCH * EZ)
                                        - qt.rotate(q_s, port))) * EZ, axis=-1)
        if record:
            log.append(dict(
                t=t, p=p, v=v, q=q, w=w, q_station=q_s, phase=phase.copy(),
                lateral=lateral, gap=gap, angle=angle, rate=rate,
                force=force, torque=torque, gap_ref=gap_ref.copy(),
                spin=norm(w), est_error=(qt.angle_between(est.attitude(t), q_s)
                                         if ready else np.full(n, np.nan)),
                est_rate_error=(norm(est.rate(t) - station.rate(t))
                                if ready else np.full(n, np.nan))))
        touch = active & (gap <= 0) & (phase == FINAL)
        if touch.any():
            checks = np.stack([
                lateral <= MAX_LATERAL, angle <= MAX_ANGLE, rate <= MAX_RATE,
                (closing >= V_CONTACT_RANGE[0]) & (closing <= V_CONTACT_RANGE[1])
            ], axis=-1)
            names = ("lateral", "angle", "angular rate", "closing speed")
            for i in np.flatnonzero(touch):
                out["success"][i] = checks[i].all()
                out["cause"][i] = ("docked" if checks[i].all()
                                   else names[int(np.argmin(checks[i]))])
            for key, value in (("lateral", lateral), ("angle", angle),
                               ("closing", closing), ("rate", rate)):
                out[key][touch] = value[touch]
            out["time"][touch] = t
            phase[touch] = DOCKED
            active &= ~touch
        if not active.any() and not record:
            break
        if record and not active.any() and t > np.nanmax(out["time"]) + 8:
            break

        # ================= propagate the truth
        mdot = (np.abs(force).sum(1) + np.abs(torque).sum(1) / ARM) / (ISP * G0)
        out["propellant"] += active * mdot * dt
        out["spin_time"] += active * (norm(w) > 0.5 * c["omega"]) * dt
        out["peak_force"] = np.maximum(out["peak_force"],
                                       active * np.abs(force).max(1))
        hs = dt / SUBSTEPS
        keep = np.exp(-hs / TAU_THR)
        for _ in range(SUBSTEPS):
            force = force_cmd + (force - force_cmd) * keep
            torque = torque_cmd + (torque - torque_cmd) * keep
            total = torque + qt.cross(-c["com_offset"], force)
            q_half = qt.multiply(x[:, :4], qt.from_rotvec(x[:, 4:] * hs / 2))
            acc = qt.rotate(q_half, force) / c["mass"][:, None]
            p = p + v * hs + acc * hs**2 / 2
            v = v + acc * hs
            x = rk4_step(x, J, J_inv, total, hs)
        drift_v = drift_v + noise * c["accel_bias"] * dt
        drift_p = drift_p + drift_v * dt
        docked = phase == DOCKED                     # rigidly attached
        if docked.any() and record:
            tn = t + dt
            qn = station.attitude(tn)
            x[docked] = np.concatenate([qn, station.rate(tn)], axis=-1)[docked]
            p[docked] = qt.rotate(qn, port + H_HATCH * EZ)[docked]
    if record:
        out["log"] = {k: np.array([row[k] for row in log]) for k in log[0]}
    out["station"], out["port"] = station, port
    return out
