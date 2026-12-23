"""Project assumptions (section 3 of the proposal). SI units."""
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

G0 = 9.80665
RPM = 68.0
OMEGA = RPM * 2 * np.pi / 60          # 7.12 rad/s

# Station: thin ring, z axis = docking port axis
M_STATION = 200_000.0
R_STATION = 32.0
JZ = M_STATION * R_STATION**2         # about the spin axis
JT = JZ / 2                           # about a diameter
J_STATION = np.array([JT, JT, JZ])
H_PORT = 6.0                          # port height above the center of mass

# Shuttle
M_SHUTTLE = 30_000.0


# Phase 2: shuttle attitude (body z = docking axis)
J_SHUTTLE = np.array([1.5e5, 3.0e5, 4.0e5])
ARM = 5.0                             # thruster lever arm
ISP = 300.0
DT_CTRL = 0.02                        # control period: 50 Hz
T_SPINUP = 60.0                       # minimum spin-up time
T_BLEND = 10.0                        # from mean axis to true port attitude
MAX_ANGLE = np.radians(2.0)           # contact limits
MAX_RATE = np.radians(0.5)
# Phases 3-6: translation, sensors, actuators
H_HATCH = 2.2                         # shuttle hatch below its center of mass
F_MAX = 40e3                          # thruster force per body axis [N]
TAU_MAX = 100e3                       # thruster torque per body axis [N m]
TAU_THR = 0.02                        # thruster lag [s]
V_MAX = 1.0                           # approach speed limit [m/s]
HOLD_GAP = 15.0                       # hold point, port to hatch [m]
GATE_GAP = 1.0                        # last go / no-go point [m]
V_CONTACT = 0.06                      # design closing speed [m/s]
MAX_LATERAL = 0.05                    # contact limits
V_CONTACT_RANGE = (0.03, 0.10)
CAMERA_DELAY = 0.05                   # known part of the camera latency [s]
PROP_RESERVE = 2000.0                 # assumed RCS propellant budget [kg]
