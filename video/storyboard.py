"""The two films, shot by shot. One bar of music lasts 2.5 s and every cut
falls on a bar. Numbers come from the saved simulation results.

camera: eye and focus move from the first to the second point. axes says where
the points live: "space" (fixed), "station" (turns with it) or "tug".
text entries: (kind, first beat, last beat, content...)   4 beats = 1 bar.
Words between *stars* are highlighted."""
import json
from params import RESULTS

SUN = (0.75, -0.55, 0.42)
LOW_SUN = (-0.80, 0.55, 0.16)


def numbers():
    v = json.loads((RESULTS / "verdicts.json").read_text())
    return dict(runs=sum(v["control"]["causes"].values()),
                ok=100 * v["control"]["success"], fuel=v["propellant"]["median"],
                window=v["crew"]["cabin windows, 3.8 m"],
                port=100 * v["structure"]["port_ok"])


# Optional music file given with --music: (film time, time in the file) pieces.
# The loudest moment of the track, at 139.3 s, falls on the contact.
MUSIC_CUES = {"full": [(0.0, 1.8)], "short": [(0.0, 103.05), (40.0, 224.0)]}


def storyboard(fmt):
    n = numbers()
    return full(n) if fmt == "full" else short(n)


def shot(bars, eye, focus, text=(), axes="space", at=20.0, speed=1.0, lens=35,
         sun=SUN, **more):
    """at: simulated time of the first frame, or contact=beats for a shot in
    which the ports touch at that beat."""
    return dict(bars=bars, eye=eye, focus=focus, text=list(text), axes=axes,
                at=at, speed=speed, lens=lens, sun=sun, **more)


def full(n):
    return [
        # --- opening
        shot(3, [(92, -118, 30), (74, -96, 24)], [(0, 0, 4), (0, 0, 4)],
             lens=40, sun=LOW_SUN, fade_in=2.0, alarm=True, debris=46,
             debris_size=1.6, at=2, text=[
                 ("caption", 4, 12, "A station is *out of control*.")]),
        shot(2, [(33, -48, 9), (24, -52, 4)], [(20, 0, 2), (14, 0, 2)], lens=24,
             alarm=True, debris=26, at=10, text=[
                 ("number", 0, 8, 68, 0, "RPM", "more than one turn every second")]),
        shot(3, [(-15, -9, 7.5), (-10.5, -9.5, 5.5)], [(1, 0, -1.6), (1.5, 0, -1.2)],
             axes="tug", lens=30, alarm=True, debris=22, debris_size=.5, at=14,
             text=[("caption", 1, 12, "A *30-ton shuttle* has to dock with it.")]),
        shot(2, [(8.6, -5.6, 2.6), (7.2, -5.2, 2.0)], [(1.6, 0, .1), (1.8, 0, .1)],
             axes="tug", lens=34, at=22, alarm=True),
        shot(3, [(40, -52, 40), (31, -40, 33)], [(0, 0, 14.5), (0, 0, 15)], lens=30,
             at=20, text=[("title", 1, 12, "DOCKING AT 68 RPM",
                           "a guidance, navigation and control study")]),
        shot(4, [(-70, -60, 26), (-52, -72, 30)], [(0, 0, 8), (0, 0, 8)], lens=30,
             sun=LOW_SUN, dim=.42, text=[
                 ("caption", 0, 4, "Is it possible? That is *four questions*."),
                 ("list", 4, 16, ["Can the autopilot do it?",
                                  "Can the crew survive it?",
                                  "Is there enough propellant?",
                                  "Will the docking port hold?"])]),
        # --- the wobble
        shot(3, [(6.5, -8.5, 17), (3.4, -4.4, 12.0)], [(0, 0, 6), (0, 0, 6)],
             kind="wobble", lens=35, chapter="THE WOBBLE", text=[
                 ("caption", 1, 11, "Tilt the spin axis by *one degree*, and the "
                                    "port starts moving in circles.")]),
        shot(2, [(.95, -1.45, 8.3), (.60, -.90, 7.45)], [(0, 0, 6), (0, 0, 6)],
             kind="wobble", lens=35, text=[
                 ("number", 0, 8, 10.5, 1, "CM", "circle of the port, twice per turn")]),
        shot(3, [(-13, -11, 10.5), (-10, -13, 11.5)], [(0, 0, 6), (0, 0, 6)],
             kind="wobble", lens=32, text=[
                 ("bars", 0, 12, "THRUST TO FOLLOW IT",
                  [("needed", 319, "kN"), ("available", 40, "kN")]),
                 ("caption", 5, 12, "Only a *much smaller* wobble is acceptable.")]),
        # --- matching the spin
        shot(3, [(13, -11, 28), (11, -12, 27)], [(0, 0, 22.6), (0, 0, 22.6)],
             lens=32, at=52, chapter="MATCH THE SPIN", hud="sync", text=[
                 ("caption", 1, 12, "On the spin axis, the shuttle starts to *turn*.")]),
        shot(5, [(23, -30, 41), (15, -20, 36)], [(0, 0, 17.5), (0, 0, 19)],
             axes="station", lens=30, at=30, speed=5, hud="sync", text=[
                 ("caption", 1, 11, "Seen from the station, it slows down..."),
                 ("caption", 13, 20, "...until both *turn together*.")]),
        # --- the delay
        shot(3, [(4.5, -13.5, 26), (3.5, -11.5, 25)], [(0, 3.2, 7), (0, 3.2, 7)],
             axes="station", run="nopredict", at=138, lens=33, arrows=True,
             chapter="THE DELAY", hud="angle", text=[
                 ("caption", 0, 5, "Every camera picture is *50 ms late*."),
                 ("number", 5.5, 12, 20.4, 1, "DEG", "error when the autopilot trusts it")]),
        shot(3, [(3.5, -11.5, 25), (2.5, -10.0, 24)], [(0, 3.2, 7), (0, 3.2, 7)],
             axes="station", at=138, lens=33, arrows=True, hud="angle", text=[
                 ("caption", 0, 6, "A *Kalman filter* learns the motion..."),
                 ("caption", 6, 12, "...and *predicts* where the port will be.")]),
        shot(2, [(2.5, -10.0, 24), (1.6, -9.0, 23)], [(0, 3.2, 7), (0, 3.2, 7)],
             axes="station", at=146, lens=33, dim=.24, text=[
                 ("code", 0, 8, "navigation.py", "Spinner.attitude"),
                 ("caption", 3, 8, "The *real code*: the motion has an exact "
                                   "solution.")]),
        shot(2, [(1.6, -9.0, 23), (.8, -8.2, 22)], [(0, 3.2, 7), (0, 3.2, 7)],
             axes="station", at=151, lens=33, dim=.24, text=[
                 ("trace", 0, 8),
                 ("caption", 3, 8, "Same camera, same delay. *2000 times* more "
                                   "accurate.")]),
        # --- final approach
        shot(3, [(20, -16, 19), (18, -18, 17)], [(0, 0, 8), (0, 0, 8)],
             axes="station", at=148, lens=32, dim=.24, chapter="THE AUTOPILOT",
             text=[("code", 0, 12, "mpc.py", "MPC.solve"),
                   ("caption", 5, 12, "MPC: *25 future steps*, solved again five "
                                      "times per second.")]),
        shot(3, [(19, -21, 17), (15, -19, 14)], [(0, 0, 8), (0, 0, 8)],
             axes="station", contact=36, lens=32, chapter="FINAL APPROACH",
             hud="dock", text=[
                 ("caption", 1, 12, "Attitude: *LQR*, 50 times per second.")]),
        shot(3, [(-7.8, -9.6, 11.0), (-6.0, -9.8, 9.9)], [(0, 0, 7.4), (0, 0, 7.2)],
             axes="station", contact=24, lens=32, hud="dock", text=[
                 ("caption", 1, 12, "Position: *MPC*, looking 5 seconds ahead.")]),
        shot(4, [(3.3, -4.6, 6.9), (2.9, -4.1, 6.55)], [(0, 0, 6.2), (0, 0, 6.15)],
             axes="station", contact=12, lens=30, hud="dock", impact=12, text=[
                 ("caption", 1, 10, "Six centimeters per second."),
                 ("stamp", 12, 16, "CONTACT")]),
        # --- Monte Carlo
        shot(3, [(62, -40, 30), (66, -28, 34)], [(0, 0, 4), (0, 0, 4)], dim=.26,
             lens=32, at=176, chapter="THE LIMITS",
             sun=LOW_SUN, text=[
                 ("chart", 0, 12, "rpm"),
                 ("caption", 6, 12, "The force grows with the *square* of the spin.")]),
        shot(3, [(66, -28, 34), (68, -16, 38)], [(0, 0, 4), (0, 0, 4)], dim=.26,
             lens=32, at=176, sun=LOW_SUN, text=[
                 ("chart", 0, 12, "tilt"),
                 ("caption", 6, 12, "Above *0.1 degrees*, success collapses.")]),
        shot(3, [(68, -16, 38), (66, -4, 40)], [(0, 0, 4), (0, 0, 4)], dim=.26,
             lens=32, at=176, sun=LOW_SUN, text=[
                 ("scatter", 0, 12),
                 ("caption", 6, 12, "Each dot is *one simulated docking*.")]),
        # --- verdicts
        shot(2, [(9, -13, 13), (7.6, -12, 12)], [(0, 0, 7.8), (0, 0, 7.8)],
             axes="station", at=172, lens=30, dim=.66, chapter="THE VERDICT", text=[
                 ("verdict", 0, 8, "CONTROL", "YES", n["ok"], 1, "%",
                  f"of {n['runs']} random dockings", "good")]),
        shot(2, [(7.9, -3.4, 2.7), (7.2, -2.6, 2.9)], [(3.1, 0, .5), (3.1, 0, .5)],
             axes="tug", at=172, lens=33, dim=.66, text=[
                 ("verdict", 0, 8, "CREW", "ONLY ON THE AXIS", n["window"], 0, "g",
                  "at the front windows", "bad")]),
        shot(2, [(-7.5, -5.4, 3.0), (-6.9, -6.0, 2.4)], [(-2.7, 0, 0), (-2.7, 0, 0)],
             axes="tug", at=172, lens=33, dim=.66, text=[
                 ("verdict", 0, 8, "PROPELLANT", "YES", n["fuel"], 0, "kg",
                  "used, 2000 kg available", "good")]),
        shot(2, [(4.6, -4.9, 6.8), (4.0, -5.4, 6.6)], [(0, 0, 6.3), (0, 0, 6.3)],
             axes="station", at=172, lens=33, dim=.66, text=[
                 ("verdict", 0, 8, "STRUCTURE", "STRONGER PORT NEEDED", n["port"], 0,
                  "%", "of dockings within port limits", "warn")]),
        # --- stopping and closing
        shot(3, [(52, -60, 40), (70, -84, 50)], [(0, 0, 3), (0, 0, 3)], lens=32,
             at=172, chapter="AND THEN?", text=[
                 ("caption", 0, 4, "The station *still spins*."),
                 ("number", 4, 12, 99, 0, "TONS",
                  "of propellant to stop it: three times the shuttle")]),
        shot(4, [(105, -150, 30), (150, -205, 44)], [(0, 0, 27), (0, 0, 36)],
             lens=38, at=172, sun=LOW_SUN, fade_out=1.6, text=[
                 ("title", 0, 8, "POSSIBLE. BUT ONLY JUST.", ""),
                 ("title", 8, 16, "PORTFOLIO",
                  "https://em-magno-portfolio.pages.dev/it/")]),
    ]


def short(n):
    return [
        shot(1.5, [(58, -92, 30), (48, -78, 25)], [(0, 0, 6), (0, 0, 6)], lens=30,
             at=2, sun=LOW_SUN, fade_in=.5, alarm=True, debris=40,
             debris_size=1.3, text=[
                 ("caption", 0, 6, "This station is *out of control*.")]),
        shot(2, [(66, -78, 52), (50, -60, 44)], [(0, 0, 10), (0, 0, 10)], lens=34,
             at=20, alarm=True, text=[
                 ("number", 0, 8, 68, 0, "RPM", "can you dock with this?")]),
        shot(2, [(9.5, -11, 4.5), (11, -8.4, 3.4)], [(0, 0, 0), (0, 0, 0)],
             axes="tug", lens=33, at=16, text=[
                 ("caption", 0, 8, "This *30-ton shuttle* has to try.")]),
        shot(3, [(27, -35, 46), (19, -25, 41)], [(0, 0, 16), (0, 0, 17)],
             axes="station", lens=33, at=53, speed=5, hud="sync", text=[
                 ("caption", 0, 12, "First, *match the spin*.")]),
        shot(2, [(6, -17, 31), (5, -15, 29)], [(0, 3.4, 6), (0, 3.4, 6)],
             axes="station", run="nopredict", at=140, lens=34, arrows=True,
             hud="angle", text=[("caption", 0, 8, "But the camera is *50 ms late*.")]),
        shot(2, [(5, -15, 29), (4, -14, 28)], [(0, 3.4, 6), (0, 3.4, 6)],
             axes="station", at=140, lens=34, arrows=True, dim=.28, text=[
                 ("code", 0, 8, "navigation.py", "Spinner.attitude"),
                 ("caption", 1, 8, "This code *predicts the future*.")]),
        shot(3, [(-9, -11, 11), (-6.8, -9.4, 9.4)], [(0, 0, 7.2), (0, 0, 7)],
             axes="station", contact=8, lens=33, hud="dock", impact=8, text=[
                 ("caption", 0, 7, "Six centimeters per second."),
                 ("stamp", 8, 12, "CONTACT")]),
        shot(1.5, [(14, -19, 15), (12.5, -17.5, 14)], [(0, 0, 7), (0, 0, 7)],
             axes="station", at=172, lens=33, dim=.28, text=[
                 ("scatter", 0, 6),
                 ("caption", 1, 6, "Each dot is *one simulated docking*.")]),
        shot(1.5, [(9.6, -4.4, 3.4), (8.8, -3.6, 3.6)], [(2.9, 0, .4), (2.9, 0, .4)],
             axes="tug", at=172, lens=33, dim=.66, text=[
                 ("verdict", 0, 6, "CREW", "ONLY ON THE AXIS", n["window"], 0, "g",
                  "at the front windows", "bad")]),
        shot(1.5, [(5.8, -6.4, 7.0), (5.2, -6.8, 6.8)], [(0, 0, 6.3), (0, 0, 6.3)],
             axes="station", at=172, lens=33, dim=.66, text=[
                 ("verdict", 0, 6, "PORT", "TOO WEAK", n["port"], 0, "%",
                  "of dockings within its limits", "warn")]),
        shot(3.5, [(74, -90, 56), (104, -128, 70)], [(0, 0, 4), (0, 0, 4)], lens=34,
             at=172, sun=SUN, fade_out=.9, text=[
                 ("number", 0, 7, 99, 0, "TONS", "of propellant to stop it"),
                 ("title", 8, 14, "ONLY JUST POSSIBLE",
                  "https://em-magno-portfolio.pages.dev/it/")]),
    ]
