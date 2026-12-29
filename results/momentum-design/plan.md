# Where the momentum-free model breaks, and a 2d6 designed for thrown dice

2026-12-29. Written before the shape survey or any design run.

**Question.** Can one uniform-density die give 2d6 odds over a stated class of throws, and what predicts how far its odds sit
from the momentum-free ones?

**Throw class.** Uniform random orientation, hard flat table. Restitution 0.39, 0.57, 0.74; friction 0.3, 0.6; three launches
(`tabletop`, `energetic`, and `top`, a hard vertical spin, the style known to be remembered longest). 18 cells. A gentle drop is
reported but is outside the class.

**Score.** For each cell, the number of rolls needed to tell the die from true 2d6: n = 11 / sum_k (p_k - q_k)^2 / q_k over the
six pairs {2,12}, {3,11}, {4,10}, {5,9}, {6,8}, {7} (about 80% power at the 5% level is n = 12.8 / that sum; 12.8 is used). The
score of a die is its worst cell. Counting noise inflates the sum by about (6-1)/N, which is subtracted.

**Survey.** Random centrally symmetric 12-face dice, from near-regular to as uneven as the printed one. For each: momentum-free
odds, face heights, escape barriers, inertia ratios, and simulated odds in the 18 cells. Fit on half the shapes, score on the rest.

**Predictions**
1. One exponent per cell, odds ~ (momentum-free odds)^gamma, explains most of the gap, with gamma between 2 and 3.5 and falling
   as restitution rises. (75%)
2. Adding barrier height improves held-out error by at least a quarter, because equal-area faces with different heights differ. (65%)
3. Inertia ratios add nothing useful within this family. (70%)
4. Starting near the regular dodecahedron, a die within 3% on every pair exists for any single cell. (85%)
5. No 12-face die holds all 18 cells well enough to need more than 1,000 rolls to expose. (60%)
6. MuJoCo agrees with the sign of every per-pair gap larger than 10%. (80%)

**Held out for the final design:** fresh seeds, half timestep, MuJoCo, restitution 0.48 and 0.65, friction 0.45, rounded edges,
double and half launch energy.

## Change of aim, same night, before any survey run

S would rather have a new way to compute resting odds, or new theory, than a 2d6 die. Fable and astra (gpt-6.3) each gave an
independent view; both would drop Lean as the main line. The survey and design above are on hold. New main line:

**Rolling never forgets.** A prism that rolls without slip or bounce loses a fixed share of its energy at each corner. A turn is an
affine map of the energy, so the resting face is periodic in the logarithm of the energy and the odds have no limit as the throw
gets harder. The average over log-energy has a closed form (`sim/rolling.py`, tested against brute force).
A free body leaves the floor when its kinetic energy passes about 0.7 corner radii, so this is a statement about bodies held to
the floor, or about the last few landings.

**Flight forgets, as a power law (prediction).** In a hard bounce gravity is negligible, and impacts with fixed restitution and
friction have no energy scale. Each impact removes a share of the energy and scrambles the direction of motion by an amount that
does not depend on the energy. So the number of scrambling impacts grows like log(energy), and what is left of the launch falls
like energy^(-kappa), with kappa larger for bouncier dice.

Test: printed die, friction 0.5, restitution 0.39, 0.57, 0.74; arms `top`, `tumble`, `slide`; launch energy 1 to 256 times
1 J/kg, half kinetic and half potential. D(E) = log ratio, top over tumble, of the share of 2, 3, 11, 12.
1. D falls with energy at every restitution. (70%)
2. On log-log axes it is straight within error over at least a factor 16 in energy. (50%)
3. kappa rises with restitution. (65%)
4. The three arms converge on the same odds, so hard throws have launch-free odds for given restitution and friction. (60%)
What would kill it: D levels off above zero, or grows. Vertical spin might cool more slowly than the rest, which would do that.

## Interim, before the survey runs

- Prediction 1 above is failing. Vertical spin's effect drops from about 1.7 to 1.4 between 1x and 4x energy and then holds to 16x,
  instead of fading as a power. Tumbling and sliding throws agree with each other at every energy, and their odds hardly change
  from 1x to 256x. The full grid is still running.
- So ordinary tosses have launch-free odds, fixed by shape, bounce and friction, and it makes sense to ask for a formula.

**Survey** (`sim/survey.py`, one `tabletop` launch, friction 0.5, 10k throws per shape and bounce). Fit on `slab6` (12 faces) only.
Test, with nothing refitted, on `slab8` (16 faces), `prism`, `tet` (4 to 6 vertices, no symmetry), the printed die and the flatter
candidate. Score: root-mean-square error of log(odds) over faces, weighted by momentum-free odds, against the counting noise.
Candidates, each normalised over the faces, h = face height, s = barrier, p0 = momentum-free odds:
static p0; power p0^g; Gibbs exp(-b h); p0 exp(-b h); barrier power p0 s^k; p0^g s^k. Prediction: the last two beat the power law
on held-out families by a quarter or more (60%), and one parameter value per bounce is enough across families (50%).

**Extra candidate, added before looking at any survey output: the ladder formula.** While energy E falls, the die is re-rolled K times
per e-fold of energy, each time landing on face f with its momentum-free odds p0_f. The face keeps it if E is below the
barrier s_f. Sort faces by barrier, deepest first, W_j = p0_1 + ... + p0_j. The chance of still rolling falls by
(s_(j+1)/s_j)^(K W_j) between barriers j and j+1, and what is caught there is shared among faces 1..j in proportion to p0. One
parameter with a meaning: K = 0 is the momentum-free model, large K sends everything to the deepest wells. Nearest known work:
Pender and Uhrin's energy ladder for a rectangle, Varkonyi's splitting graph. Prediction: it beats every one-parameter
candidate on the held-out families (50%).

## Why vertical spin is special, and a test of it

The floor's normal force acts along the vertical, so it has no torque about the vertical axis through the centre. Only friction can
change the vertical angular momentum. Without friction it is conserved for ever, however many bounces there are, while the rest of
the energy drains. So the launch has two parts: one that bounces erase, and vertical angular momentum, which only friction erases.
Prediction: with energy scale 16 and restitution 0.57, the top/slide ratio of 2, 3, 11, 12 (undecided spinning tops left out and
counted) grows as friction falls: larger at 0.2 than at 0.5, and larger at 0.5 than at 1.0 (70%). Tumble/slide stays within 10% of 1
at friction 0.5 and 1.0 (75%).

## Results of the first survey, and a committed test of the corner-turning model

- **None of the committed formulas carries across families.** Fitted on `slab6`, held-out errors of log odds are 0.35 to 1.3. The
  ladder formula was not best overall. Two of my predictions are wrong: barrier height does not add a quarter to the power law
  (its fitted exponent is zero), and one constant does not serve all families.
- A walk that re-orients the die at random at each bounce moves the odds the wrong way. What the formulas lack is momentum carried
  from face to face.
- **Corner-turning model** (`sim/pivot.py`), found by exploring these same shapes, so not yet tested: the die turns about its lowest
  corner, never slips, bounces or lifts, and loses energy only when the contact changes corner. No fitted numbers. Launch: uniform
  direction, random spin axis, kinetic energy K0 = 3 (cube root of volume = 1, weight = 1), chosen on `slab6`.

**Test, fixed now.** K0 = 3, step 0.02, 40k rolls. Fresh shapes, seeds 1000 up: `slab7` (14 faces, a new family), `slab8`, `prism`,
`tet`, plus the printed die and the flatter candidate. Measure: share of rolls on the wrong face (total variation), averaged over
shapes, bootstrap over shapes. Rivals: momentum-free; power law and ladder with their `slab6` constants.
1. At restitution 0.39 it halves the momentum-free error in every family. (75%)
2. It beats both rivals in every family at 0.39 and 0.57. (60%)
3. Its error grows with restitution, since it has no bounce. (65%)
4. On the printed die it puts 2 and 12 together between 0.03 and 0.4 in 36, against 2 designed and about 0.15 simulated. (65%)
Check of the simulated truth: `slab7` again at half the step, and in MuJoCo.
