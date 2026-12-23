"""What the videos say and show. Numbers come from the saved results."""
import json
from pathlib import Path
import numpy as np
from params import RESULTS

BUILD = Path(__file__).resolve().parent / "build"
TEAL, RED, GOLD = (89, 227, 208), (255, 99, 92), (255, 200, 110)


def storyboard(fmt):
    v = json.loads((RESULTS / "verdicts.json").read_text())
    runs = sum(v["control"]["causes"].values())
    ok = 100 * v["control"]["success"]
    fuel = v["propellant"]["median"]
    window = v["crew"]["cabin windows, 3.8 m"]
    radius = v["crew"]["largest radius"]
    port = 100 * v["structure"]["port_ok"]

    run = np.load(BUILD / "camera.npz")
    mm = 1000 * run["lateral"][np.flatnonzero(run["phase"] == 5)[0] - 1]
    miss = ("less than one millimeter off center" if mm < 1 else
            f"about {mm:.0f} millimeters off center")

    hook = dict(view="replay", start=6, eye=[(58, -62, 44), (44, -50, 38)],
                focus=(0, 0, 13), tall=1.45)
    sync = dict(view="replay", start=22, speed=4, chase=True, hud="sync",
                eye=[(24, -32, 40), (19, -26, 37)], focus=(0, 0, 17), tall=1.6)
    delay = dict(view="replay", start=132, chase=True, hud="angle", switch=2,
                 arrows=True, eye=[(3, -13, 27), (2, -11, 26)],
                 focus=(0, 3, 7), tall=1.75)
    dock = dict(view="replay", contact_at=3, chase=True, hud="dock",
                eye=[(21, -24, 19), (13, -17, 12)], focus=(-1, -.5, 7), hold=1.5,
                tall=1.75)
    cards = [
        ("CONTROL", "YES", f"{ok:.0f}% of {runs} random dockings", TEAL),
        ("CREW", "ONLY ON THE AXIS", f"{window:.0f} g at the front windows",
         RED),
        ("PROPELLANT", "YES", f"{fuel:.0f} kg used, 2000 kg available", TEAL),
        ("STRUCTURE", "STRONGER PORT NEEDED",
         f"load within limits in only {port:.0f}% of dockings", GOLD)]
    stop = dict(view="replay", contact_at=0, eye=[(40, -44, 30), (66, -72, 48)],
                focus=(0, 0, 2), tall=1.6)

    if fmt == "short":
        return [
            dict(hook, title="Can you dock at 68 rpm?", say=[
                "This station spins at 68 rpm. Can a tug dock with it?"]),
            dict(sync, title="Match the spin", start=36, say=[
                "First, the tug spins up until both turn together."]),
            dict(delay, title="Beat the delay", switch=1, say=[
                "But the camera is 50 ms late. That is an error of 20 degrees.",
                "So the autopilot must predict where the port will be."]),
            dict(dock, title="Final approach", contact_at=1, hold=.8, say=[
                "Six centimeters per second.",
                f"Contact, {miss}."]),
            dict(title="So, is it possible?",
                 cards=[c + (w,) for c, w in zip(cards, (0, 1, 2, 2))], say=[
                f"The autopilot succeeds in {ok:.0f}% of {runs} simulations.",
                f"But the crew would feel {window:.0f} g at the windows.",
                "Fuel is fine. But a standard docking port is usually overloaded."]),
            dict(stop, title="And then?", say=[
                "Stopping the station? 99 tons of propellant. "
                "Three times the mass of the tug."]),
        ]
    return [
        dict(hook, title="Can you dock with this?", say=[
            "This station is spinning at 68 rpm. That is more than one full "
            "turn every second.",
            "Can a thirty ton tug dock with it?",
            "Let's build the complete autopilot, and find out."]),
        dict(title="One question, four tests", cards=[
            ("CONTROL", "?", "Can the autopilot meet the contact limits?", TEAL, 1),
            ("CREW", "?", "Can people survive the rotation?", RED, 2),
            ("PROPELLANT", "?", "Is there enough on board?", GOLD, 3),
            ("STRUCTURE", "?", "Will the docking port hold?", TEAL, 4)], say=[
            "Is it possible? That is really four questions.",
            "Can the autopilot do it?", "Can the crew survive it?",
            "Is there enough propellant?", "And will the port hold?"]),
        dict(view="wobble", title="Problem 1: the wobble",
             eye=[(5, -7, 17), (.45, -.7, 7.3)], focus=(0, 0, 6), tall=1.4,
             say=["A perfect spin would be easy. The real problem is the wobble.",
                  "If the spin axis is off by just one degree, the docking port "
                  "moves on a circle ten centimeters wide.",
                  "It does that twice per turn. Following it would take more "
                  "than 300 kN of thrust.",
                  "Our tug has 40. So only a much smaller wobble is acceptable."]),
        dict(sync, title="Step 1: match the spin", say=[
            "The tug first moves onto the spin axis, fifteen meters from the "
            "port.",
            "Then it spins up, in about one minute.",
            "Seen from the station, the tug seems to turn backwards, slower and "
            "slower, until it stops.",
            "Now they turn together."]),
        dict(delay, title="Problem 2: the delay", say=[
            "The next enemy is time. Each camera picture arrives 50 ms late.",
            "Meanwhile the station has turned by twenty degrees. An autopilot "
            "that trusts the picture arrives with exactly that error.",
            "So a Kalman filter learns the motion of the station, and predicts "
            "where the port will be.",
            "The error drops to about one hundredth of a degree."]),
        dict(dock, title="Step 2: final approach", say=[
            "Attitude is controlled by an LQR, fifty times per second.",
            "Position is controlled by an MPC. It looks five seconds ahead, and "
            "respects the limits of the thrusters.",
            "The last meter is flown at six centimeters per second.",
            f"Contact, {miss}."]),
        dict(title="Is it the speed?", chart="rpm", say=[
            "Up to 50 rpm, every simulated docking succeeds. At 100 rpm, less "
            "than half do.",
            "The force needed to follow the wobble grows with the square of "
            "the spin."]),
        dict(title="It is speed times wobble", chart="tilt",
             say=[
                 "Now keep 68 rpm, and change only the wobble. With an almost "
                 "perfect spin, every docking works.",
                 "Above one tenth of a degree, success collapses."]),
        dict(title="The four verdicts",
             cards=[c + (w,) for c, w in zip(cards, (0, 1, 3, 4))], say=[
            f"Control: yes. {ok:.0f}% of {runs} random dockings succeed, with "
            "every error active.",
            f"Crew: at the front windows they would feel {window:.0f} g.",
            f"Only a seat within {100*radius:.0f} centimeters of the axis stays "
            "below 5 g.",
            f"Propellant: yes. About {fuel:.0f} kilograms are enough.",
            "Structure: the spinning tug pulls sideways on the port. In most "
            "dockings a standard port would be overloaded."]),
        dict(stop, title="After docking: 99 t to stop", say=[
            "One last problem. Now you have to stop the station.",
            "With the thrusters of the tug, that takes 99 tons of propellant. "
            "More than three times the mass of the whole tug.",
            "You would need thrusters on the rim, and a separate mission."]),
        dict(hook, title="Possible. But only just.", start=140,
             eye=[(38, -44, 29), (64, -70, 47)], hold=2, say=[
            "So: docking at 68 rpm is possible, if the station spins almost "
            "perfectly, the port is strong enough, and nobody sits by the "
            "window.",
            "The code and the full technical report are linked in the "
            "description."]),
    ]
