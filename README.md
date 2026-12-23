# Spinning station docking

Can a 30 t tug dock with a station that spins at 68 rpm? This project answers
with a complete guidance, navigation and control simulation in Python, more
than 2,000 closed-loop Monte Carlo dockings and an AIAA-style technical report.

![Results](gnc/results/phase5_verdict.png)

| Question | Answer |
|---|---|
| Can the autopilot do it? | Yes: 94.8% of 500 random dockings, if the spin axis is within about 0.08 deg of the port axis |
| Can a crew take it? | Only within 1 m of the axis (5 g limit); about 20 g at the cabin windows |
| Is the propellant enough? | Yes: 778 kg median, 1,391 kg maximum, 2,000 kg available |
| Does the port hold? | Not a standard one: loads stay within IDSS limits in only 39% of dockings |
| Can the tug then stop the station? | No: about 99 t of propellant, more than three times the tug mass |

What limits docking is the thrust needed to follow the wobble. It grows with
the square of the spin rate, so success falls from 100% at 50 rpm to 44% at
100 rpm.

Full analysis, assumptions and limits: [report/gnc_report.pdf](report/gnc_report.pdf).

## How it works

- **Station**: torque-free rigid body with wobble and an eccentric port.
- **Navigation**: 50 Hz camera with 50 ms latency, a 15-state multiplicative
  EKF and closed-form prediction of the station motion.
- **Attitude**: LQR with integral action and feedforward, 50 Hz.
- **Position**: constrained MPC, 5 s horizon, solved by a batched ADMM.
- **Logic**: observe, align, synchronize, approach, final, abort.

## Run it

Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cd gnc
python phase3_verify.py
python docking_view3d.py --chase
```

| Phase | Checks and plots | Monte Carlo | 3D |
|---|---|---|---|
| 1 Rotation | `phase1_verify.py` | `phase1_montecarlo.py` | `phase1_view3d.py` |
| 2 Synchrony | `phase2_verify.py` | `phase2_montecarlo.py` | `phase2_view3d.py` |
| 3 Approach | `phase3_verify.py` | `phase3_montecarlo.py` | `docking_view3d.py --case ideal` |
| 4 Realism | `phase4_verify.py` | `phase4_montecarlo.py` | `docking_view3d.py --case nopredict` |
| 5 Verdict | `phase5_verdict.py --plot` | `phase5_verdict.py` | `docking_view3d.py --case camera` |
| 6 Braking | `phase6_braking.py` | included | - |

Phases 3 to 5 take from one to about ten minutes on a 24-thread computer.
`python report/build.py` rebuilds the report and `python video/make_video.py
full` renders the video (Windows only, because it uses a system voice).

The station and the tug are original designs. This is a study of an invented
scenario, not flight software.
