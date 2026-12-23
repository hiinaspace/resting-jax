# Does a throw forget how it was launched before its outcome is fixed?

**No, not in general.** At restitution 0.39 the launch still matters: a spin-heavy throw gives 1.55 times as many 2s and 12s as
a translation-heavy throw of equal energy (95% CI 1.49 to 1.63). At 0.74 the launch is forgotten (1.03, CI 1.00 to 1.07). At
0.57 the memory is small and the two timesteps give different verdicts, so I call it undecided.

**What is remembered is spin about the vertical axis.** Put the same spin energy about a horizontal axis and the odds
match a slide within 3%.

**The memory is small next to the effect it modifies.** Launch style moves the 2 and 12 between 0.05 and 0.13 in 36. No throw
tested came near the designed 1 in 36.

![Effect sizes](effect.png)

*Left and middle: the planned comparison. Dashed lines are the limits fixed before running. Right: the follow-up on spin axis,
rigid impacts. Bars are 95% intervals.*

| Restitution | 2/12 ratio spin/slide, base step | Half step | Capture ratio at the 2/12 saddle, base / half | Total variation, base / half | Launch forgotten? |
|---|---|---|---|---|---|
| 0.39 | 1.55 [1.49, 1.63] | 1.58 [1.47, 1.70] | 1.58 / 1.60 | 0.015 / 0.016 | **No** |
| 0.57 | 1.15 [1.11, 1.20] | 1.26 [1.18, 1.34] | 1.15 / 1.27 | 0.011 / 0.012 | **Undecided** |
| 0.74 | 1.03 [1.00, 1.07] | 1.00 [0.95, 1.05] | 1.02 / 0.99 | 0.006 / 0.005 | **Yes** |

Rigid impacts, friction 0.5, 1 million throws per arm at the base step (0.1 ms) and 400k at half. "Forgotten" means total
variation below 0.03 and both ratios within 0.80 to 1.25. At 0.57 the base step passes and the half step does not; the two differ
by 2.3 standard errors, which may be chance or a small timestep effect. Total variation counts how many rolls change outcome:
under 2% everywhere, so the common numbers barely notice the launch.

## Method

I replaced the inherited approach, counting final faces from brute-force MuJoCo rolls ([why](plan.md)):

- **Rolls stop once the outcome is fixed:** when the energy is below every saddle around a face, the die must end on it. In 4,500
  rolls continued to rest, this named the wrong face once.
- **Two contact models.** A new simulator uses rigid impacts with exact restitution; MuJoCo's spring contact is the check, at 50k
  throws per arm. MuJoCo agrees at 0.39 in direction and size, 1.41 [1.14, 1.75] and 1.38 [1.13, 1.66] at half the step, but
  has too few throws to give a verdict there alone.
- **State is recorded at each energy crossing,** which is how the carrier below was found.

## What carries the memory

![Memory against energy](memory.png)

*Difference between the spin and slide arms (Kolmogorov-Smirnov distance; total variation for the face) as energy falls. d is the
height of the 2/12 face, 12 mm.*

I predicted horizontal motion would be the carrier. That was wrong. Grouping throws by vertical spin removed the launch effect
(1.35 became 0.97 at 0.39); grouping by horizontal motion did not (1.16). Because that was found after the fact, I committed a
prediction and tested it with new launches:

| 2, 3, 11 or 12, relative to slide | e = 0.39 | 0.57 | 0.74 |
|---|---|---|---|
| Spin axis vertical | 1.61 [1.58, 1.65] | 1.49 [1.46, 1.52] | 1.23 [1.20, 1.26] |
| Spin axis horizontal | 1.00 [0.98, 1.03] | 0.97 [0.95, 0.99] | 0.98 [0.96, 1.01] |

Point contacts cannot resist this spin, but that is not the cause: adding generous torsional friction in MuJoCo leaves the
vertical-axis ratio at 1.60 [1.51, 1.69], against 1.59 without.

**For the theory:** a correction that uses only shape, restitution and friction is incomplete at low bounce. It needs one more
number, the vertical spin, and as far as this test shows, only that one. A reduced model near the saddles is
therefore worth building. One constraint on it: the share of throws in the 2/12 wells as they pass that saddle (0.3% to 0.7%) is close to the
plain solid-angle share (0.6%), not the cubic phase-space share (0.0006%).

## The printed die

The result bears on it by ruling something out: throwing style does not explain a die that never rolls 2 or 12. Every style loses
about nine tenths of them. In simulation, 100 throws contain no 2 or 12 about 60% of the time, so "never" is expected unless the
die has been rolled several hundred times.

**A roll test that separates the explanations,** about 40 minutes: on one hard table, 100 ordinary throws and 100 releases, where
the die is held touching the table at a random angle and let go. Write down every number.

| If the cause is | 100 throws: 6 or 8 | 100 throws: 2 or 12 | 100 releases: 2 or 12 |
|---|---|---|---|
| Momentum (this simulation) | about 46 | 0 or 1 | about 4 (none: 2% chance) |
| Nothing; just bad luck so far | about 28 | about 6 | about 6 |
| A fault in the print | any | 0 | 0, or only one of the two numbers |

Fifty throws already tell the first two rows apart 99% of the time. The spin effect is not testable by hand: it needs about 1,400
throws of each style.

## Limits

- One shape, one friction value, one launch energy, and mostly one simulator: at 0.74 MuJoCo gives 0.14 where rigid
  impacts give 0.12. The real table's restitution is not measured.
- The print is assumed to match the design. Rounded edges are not modelled and could matter for faces this shallow.
- The larger sample was fixed after seeing the first MuJoCo runs, before any rigid-impact comparison. The limits never changed.
- The two old faults are fixed and tested. With vertex contacts the +n/-n bias is gone (chi-squared averages 5.6 for 6 degrees
  of freedom; it was 9.7).

Reproduce: `sim/run_all.sh` (3 hours, 4 CPUs), `sim/analyze_launch_memory.py`, `sim/memory_carrier.py`. All conditions:
[tables.md](tables.md). Largest wall-clock costs: rigid base step 159 s x 36 runs, half step 274 s x 12, MuJoCo 125 s x 12.
