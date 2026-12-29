# How a tumbling shape chooses its face

*For S. 29 December 2026, branch `claude/dice-proofs`. Two pages, then the evidence list.*

You leaned towards a new way to compute resting odds rather than another 2d6 die, so that became the main line.

- **There is a new fast model, and it works in simulation.** It follows a die as it rolls from corner to corner. On 100 shapes it had
  never met it puts 5 to 7% of rolls on a wrong face. Ignoring momentum, as the November die did, gives 12 to 20%.
- **It can design dice.** A 2d6 die designed with it alone is 4% wrong in the full simulator. The printed one is 26% wrong.
- **Against real dice the result is mixed.** On published drops of prisms it is good on flat ones and poor on long ones.
- **The formal proofs gave one clean theorem and little else.** You doubted that Lean (a proof checker) was the best route. So did both
  reviewers, and so do I now.

"Wrong" always means: out of all rolls, the share that the prediction puts on a wrong face.

![Predicted against simulated odds, and real prisms](fresh.png)

*Left and middle: every face of the 100 new shapes; on the line is right. Right: 41,068 real drops of pentagonal prisms.*

## The idea

The momentum-free model (Baktash and others, 2025) treats a die as if it moved through syrup: it slides downhill and stops in the first
dip. A real die arrives at each dip with speed, and a small dip can't hold it. A full simulator gets this right, but needs thousands of
small steps per throw.

The new model keeps the momentum and drops the rest. The die always stands on its lowest corner and swings about it like an upside-down
pendulum. When another corner touches down, the contact jumps there and some energy is lost; how much follows from the shape
alone. It never slips, bounces or leaves the floor. One number is chosen by hand, the starting energy. I set it on one family of
shapes before testing, and on irregular shapes it hardly matters. The model costs 17 to 72 times less per roll than our simulator.

## How well it does

Predictions were committed before the runs. Simulated table-top throw, friction 0.5, restitution (bounciness) 0.39, 20 shapes per row:

| Shapes | Ignoring momentum | Best simple formula | Corner-turning |
|---|---|---|---|
| 14 faces | 18% | 13% | **5%** |
| 16 faces | 20% | 15% | **5%** |
| Prisms | 20% | 16% | **5%** |
| Lopsided, 4 or 5 corners | 12% | 11% | **6%** |
| Random hulls, a kind never looked at before | 20% | 16% | **7%** |

It at least halved the error on every row, and beat ignoring momentum on 96 of 100 shapes. One prediction failed: I expected no row
above 6%. With more bounce (0.74) it stays at 4 to 9%, worst on prisms. For scale, our simulator and MuJoCo differ by 2 to 3%, and
sampling noise is about 1%.

**This was the second test.** An earlier one, on 90 other shapes, failed on lopsided dice. The cause was a numerical fault: the model
noticed each landing slightly late, which added energy. I fixed that without adding a constant and tested again on new shapes. A
reviewer then found a smaller leak of the same kind. Fixing it changed no row of the table by as much as 1%.

**Real dice.** Hurst and Hyde (2026) dropped eleven sizes of prism onto hard laminate. The average error in the chance of a pentagon is 9%
ignoring momentum, 7% for the new model, and 3 to 7% for our simulator depending on the bounce assumed. But die by die, the new model
beats ignoring momentum on only about half of them. It wins clearly on the flattest two, and loses on the medium ones. Its answer for
these symmetric prisms also swings with the starting energy, from 4 to 11%. Long prisms really do end on a pentagon 6 to 12% of
the time, and the model says 0 to 2%. Missing bounce is my guess at the cause; I have not tested it.

## Does it point to a better 2d6? Yes, on paper

![The new design and its simulated rolls](design.png)

The search ran nine minutes from each of six starts, using only the fast model. I threw the best one, and only that one, in the
full simulator, 45,000 times at each of three bounce settings: 3.5, 3.9 and 4.5% wrong. The flatter candidate from last week gives 9.5, 8.3
and 7.7%. Hard throws, drops, rolls and spinning it like a top give 4 to 5%, and MuJoCo gives 3%. The main flaw is 7, which
comes up 4.7 times in 36 instead of 6. It has not been printed. The shape is in `examples/corner_turning_2d6.json`.

## Where the momentum-free model holds, and where it fails

| Question | Finding |
|---|---|
| Are its odds right? | Not for thrown dice. 12 to 20% wrong on the test shapes, 26% on the printed die. It gives small faces far too much. |
| Does throwing harder fix that? | No. On the printed die, from 1 to 256 times the energy, the odds move by about 1%, and they stay far from the momentum-free ones. |
| Does the kind of throw matter? | Tumbling and sliding throws agree within about 1% at friction 0.5 and 1. At friction 0.2 they differ by 10%. |
| What about spinning it like a top? | That is different: rare faces come up 1.1 to 1.8 times as often, and more energy does not reliably cure it. Only friction can take away spin about the vertical. At friction 0.1, nearly every spun die that settled ended on 6 or 8. |
| Can a simple formula repair it? | None of the six I tried. Fitted on one family of shapes, each fails on the next. |

The middle three rows are for one shape, the printed die.

## What was proved

Take a flat polygon rolling edge over edge, with no slip or bounce. At each landing its energy `x` becomes `c x + b`, with `c` and `b` set by the
shape. From that, Lean checked two things. First, averaged over the right range of starting energies, each face's odds have an exact formula.
Second, throwing harder never hides the thrower's choice: the same *relative* precision picks the face at any strength. A tossed coin
is the opposite; the harder the toss, the finer the control needed.

The catch is that a loose die leaves the floor before the formula's full range is used, so this suits a wheel of fortune better than a
die. The step from mechanics to `c x + b` is assumed. Nothing is proved about three-dimensional or bouncing dice, or about the
new model.

## Not checked, and what is new

Not checked: any die of yours, printed or new (`d-fsj2p3xej3` is still open); rounded edges, soft tables, off-centre weight; the new model at any
friction but 0.5.

I found no earlier use of this model for resting odds, after a short search. Its parts are old: the impact rule is that of Housner's
rocking block (1963) and the rimless wheel used to study walking. Goldberg and Mirtich's estimators for factory parts (1999) are the
closest in purpose, and leave out momentum.

## Evidence

- Model: `sim/pivot_core.cpp`, `sim/pivot.py`, tests in `tests/test_pivot.py`. Simulator: `sim/roll_core.cpp`. Search: `sim/design.py`.
- `plan.md` has every prediction in order, including the failed ones. Data is in `data/`.
- Rerun: `sim/score_fresh.py data/second.jsonl`, `sim/score_checks.py data/fresh.jsonl data/fresh-checks.jsonl`, `sim/real_prisms.py 1500`,
  `sim/plot_fresh.py data/second.jsonl`, `sim/plot_design.py`. The table uses the model as committed at `78605da`.
- `lean/README.md` states each theorem in plain words. It builds from clean, has no `sorry`, and uses only the three standard axioms.
