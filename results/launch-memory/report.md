# Does a throw forget how it was launched before its outcome is fixed?

**No at restitution 0.39 and 0.57; yes, within the limits I set, at 0.74.** Each answer holds at half the timestep.

**What is remembered is spin about the vertical axis.** At equal energy, a throw spun like a top gives 2.0, 1.5 and 1.2 times as
many 2s and 12s as a sliding throw, from least to most bounce. With the same spin about a horizontal axis, the odds match a slide.

**This is small next to the effect it modifies.** Launch style moves the 2 and 12 between 0.05 and 0.13 in 36. No throw came near
the designed 1 in 36.

| Restitution | Planned test: random spin axis / slide, 2/12 ratio | Follow-up: vertical spin axis / slide, 2/12 ratio | Launch forgotten? |
|---|---|---|---|
| 0.39 | 1.55 [1.49, 1.63]; half step 1.58 [1.47, 1.70] | 2.00 [1.87, 2.13]; 2.14 [1.98, 2.32] | **No** |
| 0.57 | 1.15 [1.11, 1.20]; half step 1.26 [1.18, 1.34] | 1.54 [1.45, 1.63]; 1.55 [1.44, 1.66] | **No** |
| 0.74 | 1.03 [1.00, 1.07]; half step 1.00 [0.95, 1.05] | 1.16 [1.09, 1.22]; 1.10 [1.03, 1.17] | **Yes** |

Rigid impacts, friction 0.5, 95% intervals, 200k to 1 million throws per arm. The rule fixed beforehand: "forgotten" needs ratios
within 0.80 to 1.25 and total variation (the share of rolls that change outcome) below 0.03. The planned test alone is undecided
at 0.57, where its two timesteps give different verdicts; the follow-up decides it. Capture at the 2/12 saddle gives the same
ratios as the 2/12 odds, within 0.03. Total variation is at most 0.016 in the planned test and 0.032 for vertical spin.

![Effect sizes](effect.png)

*Left and middle: the planned test, with its limits dashed. Right: spin axis, base step.*

## Method

I replaced the inherited approach, counting final faces from brute-force MuJoCo rolls ([why](plan.md)). Rolls now stop once the
energy is below every saddle around a face, when the die must end there (wrong once in 4,500 rolls continued to rest). A new
simulator uses rigid impacts with exact restitution. MuJoCo's spring contact is the check, at 50k throws per arm: at 0.39 it
gives 1.41 [1.14, 1.75], and 1.38 [1.13, 1.66] at half the step. The state is recorded at each energy crossing.

![Memory against energy](memory.png)

*How different the two planned arms still are as energy falls (Kolmogorov-Smirnov distance; total variation for the face). d is
the height of the 2/12 face, 12 mm.*

I predicted horizontal motion would carry the memory. That was wrong: grouping throws by vertical spin removed the launch effect,
and grouping by horizontal motion did not. As that was found after the fact, I committed a prediction and tested it with new
launches, which gave the follow-up column. MuJoCo confirms it at 0.39. Friction against this spin, at a size plausible for a hard
contact, barely slows it and leaves the effect unchanged; soft cloth might not.

**For the theory:** a correction using only shape, restitution and friction is incomplete unless the die is bouncy. Vertical spin
is the one extra variable these tests call for, so a reduced model near the saddles is worth building. A constraint on it: the
share of throws in the 2/12 wells as they pass that saddle (0.3% to 0.7%) is near the plain solid-angle share (0.6%), not the
cubic phase-space share (0.0006%).

## The printed die

Throwing style does not explain a die that never rolls 2 or 12: every style loses about nine tenths of them. In simulation, 100
throws contain neither number about 60% of the time, so "never" is expected unless it has been rolled several hundred times.

**A test that separates the explanations,** about 20 minutes. *Tilt:* stand the die with 2 on top on a board, tilt slowly until it
topples, and find the direction where it goes soonest. Repeat with 12. *Throw:* 100 throws on a hard table, writing down every number.

| If the cause is | Tilt before toppling, 2 and 12 | 6 or 8 in 100 throws | 2 or 12 in 100 throws |
|---|---|---|---|
| Momentum (this simulation) | both about 13 degrees | about 46 | 0 or 1 |
| Bad luck so far | both about 13 degrees | about 28 | about 6 |
| A fault in the print | clearly less, or unequal | not predicted | 0, or only one of them |

Thirty-six or more 6s and 8s favours momentum over luck (right 98% of the time if momentum is the cause). The spin effect is out of
reach by hand: at least 1,400 throws of each style.

## Limits

- One shape, one friction value, one launch energy. The table's restitution is not measured. At 0.74 MuJoCo gives 2/12 about 0.14
  in 36 where rigid impacts give 0.12.
- The print is assumed to match the design. Rounded edges are not modelled and could matter for faces this shallow.
- Sample sizes and the vertical-spin arm were added after seeing early results, each committed before its runs. The limits never changed.
- The two known faults are fixed and tested. The +n/-n bias is gone (chi-squared averages 5.6 for 6 degrees of freedom; it was 9.7).

Reproduce: `sim/run_all.sh` (3 hours, 4 CPUs), `sim/analyze_launch_memory.py`, `sim/memory_carrier.py`. All conditions:
[tables.md](tables.md). Largest wall-clock costs: rigid base step 159 s x 36 runs, half step 274 s x 15, MuJoCo 125 s x 16.
