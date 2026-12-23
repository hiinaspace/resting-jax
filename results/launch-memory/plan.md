# Does a throw forget its launch before its outcome is fixed? Plan, written before running

## Critique of the inherited method

The goal is better inference about momentum, not more rolls. Three facts change the method.

1. **The outcome is fixed long before the die stops.** The centre of mass is never lower than the support height h(n), so
   E >= m g h(n) always. Once E is below the lowest saddle out of face f with the die inside f's well, f is certain. The old
   runs then simulated the ring-down plus 0.3 s of stillness.
2. **Final counts alone cannot say why.** The state at each downward energy crossing costs nothing extra and shows when
   launch information disappears.
3. **MuJoCo's contact is a spring.** Restitution depends on shape and speed, and must be calibrated. One soft model cannot
   say whether a result belongs to dice or to the solver.

| Option | Verdict |
|---|---|
| MuJoCo rolls | **Keep as the check**, with vertex contacts, stopping at the trap, recording crossings. |
| Event-driven rigid impacts | **Rewrite as the main tool**, in hybrid form: long steps in flight, small non-smooth steps (Moreau) near the floor. Pure event-driven code stalls when bounces pile up at rest. Restitution is then an input, exactly. |
| Reduced model near the saddles | **Not yet.** It needs the distribution of states arriving at the saddle, which is what is unknown. If the launch is forgotten, that distribution is universal at given restitution and friction, and a reduced model becomes worth building. |
| Correcting the quasi-static method | **Same dependency.** A correction using shape and restitution only can work only if the launch is forgotten. |

So this experiment decides whether the two cheaper methods can exist. It is not a substitute for them.

## Design

- **Die:** the JSON design at 28 mm. Friction 0.5. Restitution 0.39 / 0.57 / 0.74.
- **Launch:** uniform random orientation, lowest point 10 to 20 cm up, kinetic energy 0.5 J/kg (about 150 times the 2/12
  barrier). Horizontal velocity direction and spin axis are random. The *spin* arm puts 90% of kinetic energy in rotation
  (about 120 rad/s), the *slide* arm 10% (0.95 m/s). Orientation, height and directions are shared between arms.
- **Engines:** hard contact, 200k throws per arm; MuJoCo, 50k per arm. Each at a base timestep and at half of it.
- **Saddle:** the lowest one out of the 2/12 faces. Capture = the share of throws in the 2/12 well when E last falls through
  the saddle energy, among throws then in either of the two static basins that meet there.
- **Controls:** a 1 mm release at rest must be told apart from both arms. A subset runs to rest, to check the trap rule.
  Antipodal faces must agree.

## Decision rule

TV = total variation distance between the arms over the six outcome pairs. R = spin/slide ratio of the 2/12 probability.
C = the same ratio for capture at the saddle. Intervals are 95%, by bootstrap over throws.

- **Forgets:** upper bound of TV below 0.03, and the intervals of R and C inside [0.80, 1.25].
- **Remembers:** lower bound of TV above 0.03, or the interval of R or C entirely outside [0.80, 1.25].
- **Otherwise undecided** at that restitution. The overall answer is yes only if all three restitutions say *forgets*.

TV of 0.03 would take a few thousand hand rolls to notice; the 2/12 deficit being explained is a factor of ten.

## Predictions

- Forgets at 0.57 and 0.74 (70% confident). At 0.39 I am at 55%: fewer bounces separate the launch from the outcome.
- If a difference shows, the slide arm has fewer 2/12, because leftover horizontal speed keeps the die rolling over
  shallow faces.
- What survives longest is horizontal kinetic energy, not orientation.
- The 1 mm release differs from both arms by TV above 0.1.

## Amendment, after seeing the first MuJoCo runs and before any rigid-impact comparison

MuJoCo at the base step gave 2/12 ratios of 1.41 [1.14, 1.73], 1.04 [0.89, 1.22] and 1.24 [1.09, 1.44] at e = 0.39, 0.57
and 0.74, so 50k throws cannot settle the first and last. The limits stay as they are. Rigid impacts will run 1 million
throws per arm at the base step (seeds 1 to 5) and 400k at half the step (seeds 1 and 2), at every restitution whatever the
first seed shows, and the verdict is read from those. MuJoCo stays at 50k per arm and step, as a check on direction and size.

## Second amendment: a direct test of what carries the memory

Exploratory grouping of seed 1 (`sim/memory_carrier.py`) says vertical-axis spin explains the whole launch effect, and
horizontal motion, my original prediction, does not. Test by intervention: two new arms with 90% of kinetic energy in
rotation, like *spin*, but the axis is vertical (*top*) or horizontal in a random direction (*tumble*). 200k throws each,
rigid impacts, base step. Prediction: top/tumble ratio for 2, 3, 11 and 12 together is above 1.33 at e = 0.39, larger than
the spin/slide effect of 1.33, and shrinks with restitution. If tumble matches slide within 10%, the memory is vertical
spin and not spin in general. If top/tumble is within 10% of 1, the grouping misled me.

## Third amendment: is the undamped spin an artefact of point contacts?

A point contact cannot resist spin about its own normal, and that spin turned out to be the carrier. MuJoCo, e = 0.39, 50k
throws each for *top*, *tumble* and *slide*, with a torsional friction length of 0.2 mm (torque limit = 0.2 mm x normal
force). That is generous: it corresponds to a contact patch of about 0.6 mm radius at friction 0.5, where a hard plastic
edge touches over less. If top/slide falls below 1.2, the effect should not be claimed for real dice.

## Fourth amendment, after an independent review of the draft report

The review pointed out that *top* against *slide* is a stronger launch contrast than the planned pair, and passes "remembers" at
e = 0.57 at the base step (2/12 ratio 1.54 [1.45, 1.63]). It had no half-step check. Run *top* at half the step, 200k throws at
each restitution, against the existing 400k half-step slides, under the same decision rule.
