# Full-momentum simulation of the 2d6 die: does it reproduce the missing 2 and 12?

**Corrected 2026-12-23.** Two faults, neither of which changes the counts below: (1) the restitution labels were wrong. The drop
test picked a later bounce; the three settings are e = 0.39 / 0.57 / 0.74, not 0.056 / 0.323 / 0.742. (2) MuJoCo's plane-mesh
contact list is not mirror symmetric (`tests/test_roll_sim.py`), a candidate cause of the +n/-n bias under Controls.
`roll_sim.py` now uses vertex contacts by default; every run in this directory used `--contact mesh`.

Short answer: yes, and more strongly than the paper saw. With a tumbling throw (tabletop launch, friction 0.5,
restitution 0.57) the 2 and 12 faces come up at about 9% of the quasi-static rate (0.092 vs 0.993 on the
x36 scale), roughly one roll in 400 per face instead of one in 36. The 3 and 11 faces drop to 31%, the 4/10 and 7
faces to about 60%, and the 5/9 and 6/8 faces gain 36% and 65%. Across the sweep the 2/12 ratio stays between 0.02 and
0.16 for any throw with momentum. Even a release 1 mm above the floor loses 20 to 40% of the 2/12 mass.

Setup (all in `scripts/roll_sim.py`; tables and figure regenerate with `scripts/analyze_roll_sim.py`):

- Body: the design in `examples/top_reading_2d6_result.json` (12-face slab polytope, 20 hull vertices), rebuilt with
  `slab_polytope`. No STL of the printed die is in the repo, so the printed geometry is assumed equal to the JSON design.
  Scaled to 28 mm circumscribed diameter, solid PLA 1240 kg/m^3, mass 7.03 g, MuJoCo mesh inertia at uniform density.
- Floor: an infinite plane, elliptic friction cone, no walls, no rolling or torsional friction, no air.
- Engines: MuJoCo Warp 4.1.0 (warp-lang 1.20.0, float32, GPU) is the primary engine. CPU MuJoCo 4.1.0 (float64,
  `mujoco.rollout`, 12 threads) runs the same MJCF and the same seeded launch conditions as a cross-check, for the main
  condition (200k) and for the whole sweep (50k per condition).
- Timestep 0.125 ms. A roll ends when linear speed < 1 cm/s and angular speed < 0.3 rad/s hold for 0.3 s (checked every
  25 ms), or at 6 s. The resting face is the one whose outward normal best matches straight down; more than 3 degrees off
  counts as unresolved. Not-at-rest and unresolved rolls are left out of the denominators and reported.
- Bounciness: solref (timeconst 4 ms, damping ratio 0.35 / 0.2 / 0.1). Effective restitution from a drop test of a 24 mm
  PLA-density sphere from 15 cm onto the same contact settings: **0.395 / 0.568 / 0.742** (low / mid / high), from the
  first rebound height (`restitution_dt1.25e-4.json`; halving the step gives 0.398 / 0.571 / 0.744). At dt 0.5 ms the effective
  restitution is not converged (it moves by up to 0.2 against dt 0.125 ms), which is why the step is this small.
- Launch protocols (uniform random orientation on SO(3); lowest point at height h; other quantities uniform in the ranges):
  gentle: h = 1 mm, at rest. Tabletop: h 10-20 cm, horizontal speed 0.5-1.5 m/s, spin 10-40 rad/s about a random axis
  (mean launch energy 2.0 J/kg). Energetic: h 25-50 cm, 1.25-3.75 m/s, 25-100 rad/s (7.2 J/kg).

## Main condition (tabletop, mu 0.5, e 0.57, 200k rolls per engine, seed 1)

Probability of each outcome per face, x36 (a fair 2d6 end is 1.0 for a 2 or 12). Antipodal faces are averaged (see the
asymmetry note below); intervals are 95% Wilson on the averaged count. Quasi-static is `resting_probs` with 1M samples.
No roll was unresolved, not at rest or sunk (CPU: 1 of 200k unresolved).

| outcome (faces read) | quasi-static x36 | MJWarp x36 [95% CI] | CPU MuJoCo x36 [95% CI] | warp/QS | cpu/QS |
|---|---|---|---|---|---|
| 2 and 12 | 0.993 | 0.092 [0.084, 0.100] | 0.095 [0.087, 0.103] | 0.092 | 0.095 |
| 3 and 11 | 2.004 | 0.620 [0.600, 0.641] | 0.629 [0.609, 0.650] | 0.309 | 0.314 |
| 4 and 10 | 3.000 | 1.822 [1.788, 1.857] | 1.823 [1.788, 1.857] | 0.607 | 0.607 |
| 5 and 9 | 3.997 | 5.437 [5.381, 5.494] | 5.453 [5.397, 5.510] | 1.360 | 1.364 |
| 6 and 8 | 5.000 | 8.249 [8.183, 8.315] | 8.219 [8.153, 8.285] | 1.650 | 1.644 |
| 7 (both faces) | 3.006 | 1.781 [1.747, 1.816] | 1.782 [1.748, 1.816] | 0.592 | 0.593 |

Per-face counts, labels, seeds, versions and throughput are in the JSON files; the all-conditions table is `tables.md`.
Plot: `momentum_sim.png` (top left is this table; the other panels show the 2/12 ratio against measured restitution for each
launch protocol and friction, both engines).

## How the 2/12 shortfall varies (simulated / quasi-static for the 2 and 12 faces, 50k rolls per cell)

Both engines agree in every one of the 27 cells within their intervals (full table with intervals in `tables.md`).
MJWarp values:

| protocol | mu | e = 0.39 | e = 0.57 | e = 0.74 |
|---|---|---|---|---|
| gentle | 0.3 | 0.79 | 0.74 | 0.67 |
| gentle | 0.6 | 0.71 | 0.69 | 0.61 |
| gentle | 1.0 | 0.71 | 0.71 | 0.59 |
| tabletop | 0.3 | 0.046 | 0.060 | 0.104 |
| tabletop | 0.6 | 0.062 | 0.110 | 0.159 |
| tabletop | 1.0 | 0.059 | 0.092 | 0.161 |
| energetic | 0.3 | 0.022 | 0.048 | 0.095 |
| energetic | 0.6 | 0.058 | 0.100 | 0.144 |
| energetic | 1.0 | 0.067 | 0.095 | 0.156 |

Reading it: (1) any launch with momentum cuts 2/12 by 6x to 45x. (2) Going from tabletop to energetic (3.6x the launch
energy) changes little once friction is 0.6 or more, and costs a further factor of about 2 at friction 0.3. (3) More
bounce helps the 2/12 faces (0.05 to 0.16 across the restitution range), probably because a bouncier die spends more of its
energy in bounces and re-randomises more often; I did not test that mechanism. (4) Friction 0.3 is the worst case; 0.6 and
1.0 are indistinguishable at this resolution. The paper's observed ratio on its own die (1.9% vs 3.3%, 0.58) is closer to
the gentle rows than to the tabletop rows.

## Controls

- Cube, same pipeline, tabletop, mu 0.5, 100k rolls: 16686, 16775, 16652, 16603, 16703, 16581 per face; chi-squared 1.5 for
  5 dof against 1/6 each. Pass.
- Timestep halving (MJWarp, die, tabletop, mu 0.5, mid, 50k rolls, same seed): dt 0.125 ms vs 0.0625 ms, chi-squared of the
  two 12-face histograms 14.1 for 11 dof; 2/12 face counts 259 vs 256. Pass.
- CPU cross-check: CPU and GPU agree on the pair-averaged distribution within intervals for the main condition (table above)
  and in all 27 sweep cells. Pass.
- Gentle launch vs quasi-static: **fails as stated.** The undamped gentle launch (100k, mu 0.5, e 0.57) gives 2/12 at 0.68,
  3/11 at 0.41, 4/10 at 0.72, 5/9 at 1.22 and 6/8 at 1.37 times the quasi-static value. A die released from 1 mm still gains
  kinetic energy rolling off its first vertex or edge, so momentum matters even there. This is not a pipeline fault: a
  diagnostic overdamped control (viscous damping 0.002 N m s/rad on the free joint, same launch, 50k rolls, tighter rest
  thresholds, up to 30 s) reproduces the quasi-static prediction. Per face x36 (damped): 1.01, 1.91, 2.91, 4.00, 5.02, 3.08
  and 0.96, 2.03, 3.04, 3.94, 5.07, 3.01, against 0.99, 2.00, 3.00, 4.00, 5.00, 3.01. The 2/12 ratio is 0.996 (0.961 to
  1.033). 468 of 50k rolls (0.9%) were unresolved there (not yet on a face at 30 s).
- Antipodal equality: **passes loosely, not at noise level.** The mean chi-squared per run over 60 die runs is 9.7 where 6.0
  is expected. In both engines the faces +n_i come out about 0.5 to 1.5% more often than -n_i for the four larger pairs
  (pooled z of 2 to 6 per pair); the 2/12 pair shows -0.9% and +0.5%, within noise. The geometry is symmetric to 1e-17, the
  asymmetry survives a permutation of the mesh vertex order (200k rerun, same seed), and exact physics should be symmetric
  (mirror-image argument), so this is an unexplained numerical effect of about 1% that I did not chase. Pair-averaged
  numbers (used above) cancel it to first order. Per-face intervals in the JSON and `tables.md` are plain binomial and do
  not include it.

## Throughput

MJWarp (RTX 4090, up to 65536 worlds per batch, dt 0.125 ms): 360 to 1500 rolls/s depending on roll length; the 200k main
run took 232 s (860 rolls/s). CPU MuJoCo, 12 threads, float64: 205 to 965 rolls/s; the 200k main run took 465 s. The small
mesh scene does not saturate the GPU, which is why the CPU is competitive. About 3.5M simulated rolls are in this directory.

## Not checked or suspicious

- Printed geometry: the repo has no STL; the JSON design is assumed to equal the print. Real prints have slight face tilt,
  rounded edges and uneven density, any of which changes narrow stable zones.
- Die size (28 mm) and contact timeconst (4 ms) were not varied.
- Soft-contact model: MuJoCo contact is a compliant spring-damper. Restitution was measured with a sphere at 1.7 m/s impact and
  varies with impact speed and shape. No rolling or torsional friction, felt, tray, walls (rolls travel metres on an infinite
  plane), air drag, or hand-release model.
- Real PLA on a table is probably between my low and high restitution settings, but I did not look up measurements.
- Launch distributions are my choices (uniform in the ranges above); the 2/12 hit rate depends on them. The rest test is
  velocity-based, guarded only by the 3 degree alignment check.
- Energetic, high-restitution cells leave up to 0.5% of rolls not at rest after 6 s (239 of 50k at worst); they are left out of
  the denominators, which biases those cells by at most that much.
- The CPU rollout restarts every 25 ms without carrying the solver warmstart; the GPU engine does not. They agree, so this
  seems harmless.
- CPU and GPU runs share seeds (same launch conditions), so their agreement checks the engine, not an independent sample.
- The unexplained 1% +n/-n asymmetry above. Float32 MJWarp issue #1729 (missed plane/convex contact): no roll sank through the
  floor and at most 0.004% were unresolved by alignment, but I did not instrument contact counts per step.
- The undamped gentle rows (ratio 0.59 to 0.79) say momentum matters even for a release at rest; they are not an engine
  miscalibration (see the damped control).
- Compute etiquette: the first MJWarp smoke test (2000 rolls, about 2.5 min) and a few CPU tests of at most 4000 rolls (seconds)
  ran before everything was routed through the GPU queue and the CPU job runner. Every run of 20k rolls or more went through them.
