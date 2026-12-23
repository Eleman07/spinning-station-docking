// AIAA-style technical report. Build with: python report/build.py
#let res = json("/gnc/results/verdicts.json")
#let f(x, d) = {
  let s = str(calc.round(x, digits: d))
  if d > 0 {
    if not s.contains(".") { s += "." }
    while s.split(".").at(1).len() < d { s += "0" }
  }
  s
}
#let c = res.control
#set document(title: "Autonomous Docking with a Station Spinning at 68 rpm", author: "Emanuele Magno")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(font: "Times New Roman", size: 10pt, lang: "en")
#set par(justify: true, first-line-indent: 0.2in, spacing: 0.65em, leading: 0.55em)
#set math.equation(numbering: "(1)")
#set heading(numbering: "I.A.")
#show heading.where(level: 1): it => align(center, block(above: 1.4em, below: 0.8em, text(size: 11pt, weight: "bold")[
  #if it.numbering != none [#counter(heading).display("I.") #h(0.4em)]#it.body]))
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.7em, text(size: 10pt, weight: "bold")[
  #numbering("A.", counter(heading).get().at(1)) #h(0.4em)#it.body])
#show figure.caption: it => text(weight: "bold", size: 9pt)[#it.supplement #context it.counter.display(it.numbering) #h(0.6em)#it.body]
#set figure.caption(position: bottom)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure(supplement: [Fig.])
#show figure: set block(above: 1.2em, below: 1.2em)
#let tbl(cols, ..cells) = table(columns: cols, stroke: none, inset: (x: 7pt, y: 3.2pt), align: left,
  table.hline(stroke: .8pt), ..cells, table.hline(stroke: .8pt))

#align(center)[
  #text(size: 17pt, weight: "bold")[Autonomous Docking with a Station Spinning at 68 rpm: \ LQR/MPC Architecture and Monte Carlo Feasibility Assessment]
  #v(0.6em)
  #text(size: 11pt)[Emanuele Magno] \
  #text(style: "italic")[Independent project, December 2026]
]
#v(0.6em)
#pad(x: 0.45in)[#set par(first-line-indent: 0.2in)
  #strong[A software-in-the-loop study asks whether a 30 t tug can dock with an uncontrolled station that rotates at 68 rpm. The guidance, navigation and control architecture combines a camera-based multiplicative extended Kalman filter with closed-form prediction of the torque-free station motion, a linear quadratic regulator with feedforward and integral action for attitude, and a constrained model predictive controller for position. The question is divided into four independent verdicts: control, crew, propellant and structure. In #c.causes.values().sum() Monte Carlo runs with dispersed initial states, inertia, sensor errors and latency, #f(100 * c.success, 1)% of the dockings satisfy all contact limits. Without latency compensation the attitude error at contact is 20.4 deg and docking fails. The limiting factor is the thrust needed to follow the wobble of the port, which grows with the square of the spin rate: success falls from 100% at 50 rpm to 44% at 100 rpm, and at 68 rpm it falls quickly when the tilt of the spin axis exceeds 0.08 deg. A crew would have to sit within 1 m of the axis, and in most dockings the port loads exceed the design limits of the International Docking System Standard. Stopping the station afterwards would need about 99 t of propellant with a 5 m thruster arm, more than three times the mass of the tug.]
]

#heading(numbering: none)[Nomenclature]
#[#set par(first-line-indent: 0in)
#table(columns: (0.75in, 0.15in, 1fr), stroke: none, inset: (x: 2pt, y: 2pt),
  [$bold(c)$], [=], [position of the station center of mass, m],
  [$e$], [=], [port eccentricity from the spin axis, m],
  [$bold(F), bold(tau)$], [=], [thruster force, N, and torque, N·m],
  [$h$], [=], [center-to-center distance at contact, 8.2 m],
  [$bold(J)$], [=], [inertia matrix, kg·m#super[2]\; $J_z$ axial, $J_t$ transverse],
  [$k$], [=], [inertia ratio $(J_z - J_t) \/ J_t$],
  [$m$], [=], [tug mass, kg],
  [$bold(q)$], [=], [attitude quaternion, body to inertial],
  [$gamma$], [=], [tilt of the angular velocity from the port axis at $t = 0$, deg],
  [$delta bold(theta), delta bold(omega)$], [=], [attitude and rate errors in tug body axes, rad and rad/s],
  [$bold(omega)$], [=], [angular velocity in body axes, rad/s])]

= Introduction
#h(0.2in)Docking with an uncooperative spinning object is relevant to debris removal and to the rescue of a disabled spacecraft. The present scenario is deliberately extreme. A station of 32 m radius rotates at 68 rpm, or 408 deg/s. The number comes from popular science fiction; the vehicles, their geometry and the analysis in this work are original, and no value is claimed to describe a fictional or real spacecraft.

"Is it possible?" is too vague for a simulation. The question is split into four tests that can fail independently: whether the autopilot meets the contact limits, whether a crew tolerates the rotation, whether the propellant is sufficient, and whether the port and the station carry the loads. A fifth analysis covers what happens after contact, when the station must be stopped.

The contributions are (1) a complete six-degree-of-freedom closed loop in which the controller only sees estimated states, (2) an explicit separation of the effects of spin, wobble, latency and inertia uncertainty, and (3) a set of verdicts with their assumptions stated.

= Models
== Station
#h(0.2in)The station is a free rigid body that obeys @wie
$ bold(J)_s dot(bold(omega))_s + bold(omega)_s times (bold(J)_s bold(omega)_s) = bold(0), quad dot(bold(q)) = 1/2 bold(q) times.o vec(0, bold(omega)_s) $ <euler>
For an axisymmetric body the motion has a closed form: a precession about the angular momentum vector at the rate $|bold(H)| \/ J_t$, combined with a body spin at the rate $-k omega_z$. A numerical fourth-order Runge-Kutta solution was verified against it. Over 60 s the station completes 67.9999991 turns, the relative errors in energy and momentum stay below $5 times 10^(-9)$ for $gamma = 1$ deg, and the observed order of convergence is 4.04.

If $bold(omega)$ is tilted from the port axis, the port describes a cone. For a thin ring $J_z = 2 J_t$, so the cone angle is close to $gamma \/ 2$ and the port circles at twice the spin rate, 136 rpm. With $gamma = 1$ deg, a port 6 m above the center of mass moves on a circle of 5.24 cm radius, and following that point with a 30 t vehicle takes 319 kN (@fig1). This is the central difficulty of the problem.

#figure(image("/gnc/results/phase1_verify.png", width: 78%), caption: [Free station: conservation, nutation, port path and integrator convergence.]) <fig1>

== Tug, Actuators and Sensors
#h(0.2in)The tug is a rigid body with full inertia matrix, first-order thruster lag and saturation on each body axis. @tab1 lists the assumptions. The environment is free space without gravity gradient, drag or debris, and the mass is constant during docking because the propellant used is about 2% of it.

#figure(tbl((auto, auto),
  [*Quantity*], [*Value*], table.hline(stroke: .5pt),
  [Station mass and radius], [200,000 kg, 32 m (thin ring)],
  [Tug mass], [30,000 kg],
  [Tug principal inertias], [(1.5, 3.0, 4.0) × 10#super[5] kg·m#super[2]],
  [Force and torque limits, per axis], [40 kN, 100 kN·m],
  [Thruster lag, arm, specific impulse], [20 ms, 5 m, 300 s],
  [Attitude and position control rates], [50 Hz, 5 Hz],
  [Camera rate and latency], [50 Hz, 50 ms],
  [Camera attitude noise (1σ)], [0.15 deg per axis],
  [Camera position noise (1σ)], [5 mm + 0.2% of range],
  [Propellant reserve], [2,000 kg]),
  caption: [Baseline assumptions]) <tab1>

= Guidance, Navigation and Control
#let b(title, body) = box(stroke: .7pt, radius: 3pt, inset: 6pt, width: 100%, height: 0.82in, align(center + horizon)[
  #set par(justify: false, first-line-indent: 0in, spacing: 0.5em)
  #text(size: 9pt, weight: "bold", title) \ #text(size: 8pt, body)])
#let a(label, s) = align(center + horizon)[#text(size: 7.5pt, label) \ #text(size: 13pt, s)]
#figure(grid(columns: (1.35fr, .55fr, 1.35fr, .55fr, 1.35fr, .55fr, 1.35fr), row-gutter: 0.22in,
  b[Camera][relative pose, 50 Hz \ 50 ms old], a([pose], sym.arrow.r), b[MEKF][15 error states \ at picture time], a([state], sym.arrow.r), b[Prediction][closed form, to the \ actuation time], a([port motion], sym.arrow.r), b[Guidance][phases, spin-up profile, corridor and abort],
  b[Tug and station][6-DOF rigid bodies, wobble, eccentricity], a([force, torque], sym.arrow.l), b[Thrusters][20 ms lag \ 40 kN, 100 kN·m], a([commands], sym.arrow.l), b[Controllers][attitude: LQR, 50 Hz \ position: MPC, 5 Hz], a([], sym.arrow.l), align(center + horizon, text(size: 8pt)[reference and feedforward])),
  kind: image, caption: [Architecture. The tug measures its own attitude and rate with 1σ noise of 0.01 deg and 0.01 deg/s.]) <arch>

#h(0.2in)@arch shows the complete loop.

== Mission Phases
#h(0.2in)The autopilot observes the station until the filter covariance is small, moves to a hold point 15 m from the port on the mean spin axis, spins up in about 60 s, approaches to a gate at 1 m and then closes at 6 cm/s. The gate opens only if the estimated errors stay below 80% of the contact limits for 2 s. A violated corridor or a gate timeout triggers a retreat along the axis.

The spin-up follows a fifth-order polynomial whose duration is chosen so that the port phase matches with no residual rotation. The wobble of the station is copied only at the end of the spin-up in attitude, and only within the last 3 m in position, because the force needed grows with the distance from the center of mass.

== Navigation
#h(0.2in)A multiplicative extended Kalman filter @lefferts @markley estimates 15 error states: attitude, rate, inertia ratio $k$, center-of-mass position and velocity relative to the inertial navigation frame of the tug, and port eccentricity. Estimating the station in a nonrotating frame avoids the Coriolis and centrifugal terms of a rotating formulation.

The filter runs at the time at which each picture was taken. The controller then uses the state predicted at
$ t_"act" = t + Delta t \/ 2 + tau_"thr" $
where the prediction uses the closed-form solution of @euler, not an extrapolation. During the first 5 s the inertia ratio is kept frozen, because the initial rate error would otherwise be absorbed as a biased $k$ with an optimistic covariance.

A station with $N$ identical petals repeats every $360 \/ N$ deg. With $N = 16$, a camera at 24 frames/s sees the wheel turn backwards at 132 deg/s. One red petal and a 50 Hz camera remove the ambiguity.

== Attitude Control
#h(0.2in)With the errors expressed in tug body axes, the command is
$ bold(tau) = bold(omega) times (bold(J) bold(omega)) + bold(J) (bold(R)^top bold(alpha)_"ref" - delta bold(omega) times bold(R)^top bold(omega)_"ref" - bold(K)_i integral delta bold(theta) dif t - bold(K)_p delta bold(theta) - bold(K)_d delta bold(omega)) $ <att>
where $bold(R)$ rotates body axes to reference axes. The feedforward leaves a double integrator on each axis, for which a discrete linear quadratic regulator is optimal and inexpensive. Bryson weights @bryson give gains of 17.6 s#super[−3], 26.7 s#super[−2] and 11.4 s#super[−1]. The integral term is needed because at 68 rpm a misalignment of only 0.1 deg in the principal axes produces a constant torque in body axes. In 500 attitude-only runs with a true-state controller, 5% inertia errors and 1-deg (1σ) tilt, the plain regulator lost alignment in 8 cases, while the version with integral action kept every error below 1 deg.

== Position Control
#h(0.2in)Position is controlled in inertial axes. The periodic acceleration of the port path is applied as feedforward at 50 Hz, and a model predictive controller handles the deviation $bold(x) = (delta p, delta v)$ on each axis:
$ min_(u_0 dots u_(N-1)) sum_(i=0)^(N-1) (bold(x)_i^top bold(Q) bold(x)_i + R u_i^2) + bold(x)_N^top bold(P) bold(x)_N quad "s.t." quad |u_i| <= u_max, thin |delta v_i| <= v_max, thin |delta p_i| <= p_max $
with a 5 s horizon of 25 steps and $bold(P)$ from the discrete Riccati equation. The bound $u_max$ is the thrust left after the feedforward. All problems share the same matrices and are solved together with a batched alternating direction method of multipliers @osqp. The first command agrees with the OSQP solver within $10^(-6)$ m/s#super[2] on 100 random states.

*Choice of controller.* Attitude needs bandwidth and has no active constraint in nominal conditions, which favors the LQR. Position is slow but constrained, which favors the MPC. @tab2 compares both position controllers with the same weights. The LQR saturates the thrusters and exceeds the speed limit by a factor of four. The MPC exceeds it by 9% for a short time because the thruster lag is not in its model.

#figure(tbl((auto, auto, auto),
  [*Quantity*], [*MPC*], [*LQR*], table.hline(stroke: .5pt),
  [Maximum axis speed during alignment (limit 1 m/s)], [1.09 m/s], [4.07 m/s],
  [Time in saturation], [0.0%], [5.6%],
  [Propellant to dock], [631 kg], [864 kg],
  [Lateral error at contact], [0.14 mm], [0.13 mm]),
  caption: [Position controllers with ideal navigation, $gamma$ = 0.05 deg, $e$ = 5 mm]) <tab2>

#figure(image("/gnc/results/phase3_verify.png", width: 80%), caption: [Approach with ideal navigation. The abort case has a tilt of 0.3 deg.]) <fig3>

= Results
== Effect of Latency
#h(0.2in)A latency of 50 ms corresponds to $omega Delta t = 20.4$ deg. @fig4 shows that the uncompensated system converges smoothly to exactly that error: 20.41 deg at contact, against 0.01 deg with prediction. The filter estimates are the same in both cases; the error appears because a state that is 50 ms old is treated as current.

#figure(image("/gnc/results/phase4_verify.png", width: 80%), caption: [Estimated-state docking, prediction error, final meter and wheel illusion.]) <fig4>

== Contribution of Each Error Source
#h(0.2in)With ideal navigation and random initial conditions, 485 of 500 runs dock (97.0%). With nominal initial conditions and sensor errors, 484 of 500 dock (96.8%). All failures are aborts at the gate caused by the lateral error, and all have a tilt of about 0.09 deg or more in the ideal-navigation campaign. The sensors therefore change the accuracy at contact but hardly the success rate.

Latency must be known accurately. With $gamma = 0$ the angular error grows by 0.41 deg for each millisecond of latency error. All 25 runs succeed with an error of 4 ms and none with 6 ms, because the 2 deg limit is crossed at 4.9 ms.

== Monte Carlo Assessment
#h(0.2in)The final campaign varies all quantities in @tab3 at the same time. Of #c.causes.values().sum() runs, #f(100 * c.success, 1)% succeed, with a 95% Wilson interval of #f(100 * c.low, 1)% to #f(100 * c.high, 1)%. @tab4 reports the errors of the successful runs.

#figure(tbl((auto, auto),
  [*Quantity*], [*Dispersion*], table.hline(stroke: .5pt),
  [Station tilt $gamma$], [half-normal, σ = 0.05 deg],
  [Port eccentricity], [uniform, 0 to 1 cm],
  [Inertia ratio $k$], [normal, 0.95 ± 0.015],
  [Initial position and velocity], [uniform ± 5 m; normal, σ = 5 cm/s],
  [Initial attitude and rate; roll], [normal, σ = 1 deg and 0.1 deg/s; uniform],
  [Tug inertia; principal axes; mass], [normal, σ = 5%; 0.1 deg; 2%],
  [Center-of-mass offset], [normal, σ = 1 cm],
  [Latency knowledge], [normal, σ = 1 ms],
  [Camera alignment; accelerometer bias], [normal, σ = 0.05 deg; 1 mm/s#super[2]]),
  caption: [Dispersions, per axis where applicable]) <tab3>

#figure(tbl((auto, auto, auto, auto),
  [*Quantity at contact*], [*Limit*], [*Median*], [*95th percentile*], table.hline(stroke: .5pt),
  [Lateral error, mm], [50], [#f(c.lateral.at(0), 1)], [#f(c.lateral.at(1), 1)],
  [Angular error, deg], [2], [#f(c.angle.at(0), 2)], [#f(c.angle.at(1), 2)],
  [Angular rate error, deg/s], [0.5], [#f(c.rate.at(0), 2)], [#f(c.rate.at(1), 2)],
  [Closing speed, cm/s], [3 to 10], [#f(c.closing.at(0), 2)], [#f(c.closing.at(1), 2)]),
  caption: [Contact conditions of the successful runs]) <tab4>

The International Docking System Standard @idss allows larger misalignments (10 cm and 4 deg) but a smaller angular rate, 0.20 deg/s. The fraction of all runs that also meets those three values is #f(100 * c.idss, 1)%.

#figure(image("/gnc/results/phase5_verdict.png", width: 100%), caption: [Success against spin rate and tilt (50 runs per point, 95% intervals), and the four verdicts.]) <fig5>

*Spin rate.* With the same tilt distribution, all 200 runs between 5 and 50 rpm succeed. Success is 98% at 60 rpm, 92% at 68 and 75 rpm, 74% at 85 rpm and 44% at 100 rpm. The lateral force grows as $m omega^2$ times the wobble amplitude, so a given imperfection becomes more expensive as the spin increases. The value at 68 rpm is a separate sample of 50 runs and is consistent with the 94.8% of the main campaign.

*Tilt.* At 68 rpm all runs succeed up to 0.04 deg and 96% at 0.08 deg. Success drops to 64% at 0.10 deg, 26% at 0.15 deg and about 10% beyond. The difference between the last two points in @fig5 is within the statistical uncertainty.

*Failure cause.* All 26 failures of the main campaign are controlled aborts for lateral error at the gate, and 25 of them have a tilt above 0.08 deg. Below that value 442 of 443 runs dock. Their estimated port force exceeds 33 kN in every failed case, close to the 40 kN thrust limit.

= The Four Verdicts
== Control
#h(0.2in)The autopilot meets the contact limits in #f(100 * c.success, 1)% of the runs and aborts in the others; no run ended in an unsafe contact. *Verdict: yes, provided that the tilt of the spin axis stays below about 0.08 deg.* This is a strict condition that an uncontrolled station would satisfy only after its wobble has been damped.

== Crew
#h(0.2in)The load is $omega^2 r$. It is #f(res.crew.at("seat 0.5 m from the axis"), 1) g at 0.5 m from the axis, #f(res.crew.at("seat 1 m from the axis"), 1) g at 1 m and #f(res.crew.at("cabin windows, 3.8 m"), 1) g at the cabin windows, 3.8 m away. The assumed 5 g threshold is the upper end of the 2 to 5 g range that a NASA review gives for non-straining head-to-foot tolerance @nasa. It is met only within #f(res.crew.at("largest radius"), 2) m of the axis. The crew spends a median of #f(res.crew.at("spin time"), 0) s above half the final rate before contact alone. *Verdict: no with a conventional forward cabin; conditional with couches on the axis.* The vestibular effects of 408 deg/s are not modeled and could be disqualifying by themselves.

== Propellant
#h(0.2in)Docking takes a median of #f(res.propellant.median, 0) kg and #f(res.propellant.p95, 0) kg at the 95th percentile. #if res.propellant.fits == 1 [Every successful run stays] else [#f(100 * res.propellant.fits, 1)% of the successful runs stay] below the assumed reserve of 2,000 kg. *Verdict: yes.*

== Structure
#h(0.2in)A thin aluminum ring that carries only itself has a hoop stress $rho omega^2 r^2$ = #f(res.structure.hoop, 0) MPa. With an assumed allowable of 260 MPa, the ratio of total to load-bearing mass cannot exceed #f(res.structure.load_factor, 2), which is little for a pressurized station with equipment. After docking, the off-axis tug loads the port. The median shear is #f(res.structure.shear.at(0), 1) kN and the 95th percentile #f(res.structure.shear.at(1), 1) kN, with 95th-percentile bending of #f(res.structure.bending.at(1), 1) kN·m. Within the design limit loads of the docking standard, 16.7 kN in shear and 68.7 kN·m in bending for the ISS load set @idss, fall #f(100 * res.structure.port_ok, 1)% of the successful dockings. *Verdict: no with a standard port in most cases.* A stronger port, a smaller wobble, or tug thrusters that keep firing after contact would be required. This is an estimate, not a structural proof.

= After Docking: Stopping the Station
#h(0.2in)The docked stack keeps $J_z \/ J_t = 1.96$, so its spin remains stable. For a thruster arm $ell$ the propellant needed to stop it is
$ m_p approx (J_z omega) / (ell I_"sp" g_0) $
which gives 99 t for the 5 m arm of the tug and 15.5 t for thrusters on the rim. Integration with decreasing tug inertia confirms both values. At 100 kN·m the maneuver lasts 4.1 h. The 2 t reserve slows the station by only 1.4 rpm (@fig6). Under 2,000 random combinations of station mass (half to double), specific impulse (220 to 450 s) and arm (5 to 32 m), the propellant is below the whole mass of the tug in 57.6% of cases; these are mostly cases with a long arm. Stopping the station is a separate mission that needs thrusters on its rim.

#figure(image("/gnc/results/phase6_braking.png", width: 100%), caption: [Propellant to stop the station and sensitivity to the assumptions.]) <fig6>

= Limitations
#h(0.2in)The study is a simulation without hardware validation. The station is axisymmetric in the closed-loop runs, and its port height is assumed known. Contact dynamics, flexible modes, propellant slosh, plume impingement, thruster allocation and minimum impulse are not modeled, and a camera that always returns a valid pose is assumed. The success rate depends strongly on the assumed tilt distribution, so the sweeps in @fig5 are more informative than the single percentage. Port loads are evaluated for rigid co-rotation with worst-case phase.

= Conclusion
#h(0.2in)Docking at 68 rpm is a solvable control problem under narrow conditions. A filter that estimates the spin, wobble and eccentricity of the port, combined with prediction over the sensor latency, reduces a 20 deg error to about 0.01 deg in the nominal case. With LQR attitude control and MPC position control the tug docks in #f(100 * c.success, 1)% of the dispersed runs, and all failures are aborts.

The complete answer is less favorable. The spin axis must be aligned with the port within about 0.08 deg, the crew must sit within 1 m of the axis, and a port stronger than the present standard is needed in most cases. Even then, the tug cannot stop the station with its own thrusters. The most useful extensions are active damping of the wobble before contact, a contact and latching model, thruster allocation, and a vision pipeline in place of the synthetic pose sensor.

#heading(numbering: none)[Data Availability]
#h(0.2in)The source code, figures and this report are available at #link("https://github.com/Eleman07/spinning-station-docking"). Every number in this document is produced by the scripts in the `gnc` folder.

#bibliography("refs.yml", title: [References], style: "american-institute-of-aeronautics-and-astronautics")
