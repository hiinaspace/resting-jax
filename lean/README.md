# What is proved here, in plain words

File: [Dice/Rolling.lean](Dice/Rolling.lean). Lean 4.37.1, Mathlib v4.37.1, no `sorry`, only Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`; the file prints them).

**The object.** A polygon rolls along the floor in a plane, turning over one corner after another. It does not slip and does not
bounce. Let `x` be the kinetic energy left when its centre is straight above the corner it is turning on. When the next face lands,
the impact keeps a fixed share `c` of the energy, and the body then has to climb again. So `x` becomes `c x + b`, with `b` negative.
If that is not positive, the body cannot get over, and it stays on that face. `Roller` is a list of such pairs, repeating every `n`
faces. `Roller.cyclic` builds the pairs for a polygon whose corners lie on a circle round its centre of mass.

| Theorem | In words |
|---|---|
| `restsOn_unique` | The body rests on at most one face, so "the face it lands on" makes sense. |
| `restsOn_turn` | If the body gets all the way round once, it ends on the same face as a body launched with whatever energy it has left. |
| `never_settles` | Throwing harder never washes out the launch. There is a fixed relative precision d such that, for every face, there are launch energies as large as you like where every launch within d of that energy ends on that face. So however hard you throw, a thrower with precision d can still pick the face. It says nothing about sloppier launches: spread evenly over a whole period, the launch does wash out (next row). |
| `average_odds` | Averaged over one whole period of log(energy - `fixed`), where `fixed` is a negative constant of the shape, face `j` gets exactly the length of its own window on that scale. Divide by the period to get its odds. These odds do not depend on which period you average over. |
| `caught_le_fourth_power` | A face whose half-angle seen from the centre is `a` can only catch a body that arrives with energy below a constant times `a^4`. Its momentum-free odds are `a / pi`. This is an upper bound for that corner only; that rare faces lose more than common ones is what the numbers show, not a theorem. The constant grows as the face gets sharper. |

**What is assumed, not proved.** That a real impact without slip or bounce keeps the share of energy written in `cyclic`: angular
momentum about the new corner is conserved, the standard rimless-wheel argument (McGeer 1990; Coleman and Ruina). That the body stays
on the floor. A free body lifts off at an energy near (I + 1)/2 or below, and for the seven-sided test prism everything below that
covers only 0.4 of one period. **So for a loose die these theorems describe the last few landings, not hard throws.** Whole periods
need many faces (a free 40-gon has room for 8) or something holding the body down, as with a wheel of fortune or a magnetic die.
The 3D simulator agrees with the formula on 99.4% of 2,800 pushes below lift-off (`sim/rolling_check.py`). Those stop within one to
five landings, so they test the thresholds, not the periodicity.

**Prior art.** The per-landing map is the textbook rimless wheel. Log-periodicity near a contraction and Benford's logarithm are
also well known. What we have not seen stated is their combination for resting odds, and the contrast with a tossed coin: there the
outcome stripes thin out as the throw gets harder (Keller 1986), here they only stretch. That novelty rests on a short search.

**Not proved.** Anything about bouncing dice in three dimensions. The exact-odds construction for the momentum-free model
(`STATEMENTS.md`, C) is checked numerically only.

**Build.** `source ./env.sh && lake exe cache get && lake build` (bash; needs nix; about 8 GB).
