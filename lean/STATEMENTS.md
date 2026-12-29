# Candidate statements, written before proving anything

2026-12-29. Difficulty rises down the list. "Known" is from a short literature and Mathlib search, not a full review.

Setting for A to D: a convex body K holds its centre of mass at the origin. `u` is the down direction in the body's own
frame. `h(u) = max_{v in K} v.u` is the height of the centre above the floor.

| | Statement | Why it matters | Known? |
|---|---|---|---|
| A | The momentum-free roll is a well-defined map: at most one roll starts from each direction, so the outcome is unique. | Without it "the odds of a face" means nothing. | Standard for gradient flows of convex functions. New only as a formal statement about this model. |
| B | *Peeling.* If the foot f of a face, the foot q of one of its edges and a vertex a of that edge are all balance points, the roll from `alpha f + beta q + gamma a` is explicit: gamma runs out, then beta, and it ends on f. | It solves the model in closed form, with no numerical integration. Where every edge and vertex is a balance point, a face's odds are its solid angle. | Baktash et al. and Varkonyi know the basin arcs. I have not seen this formula. |
| C | *Every finite list of odds is exactly achievable.* For positive P_1..P_n summing to 1 there is a homogeneous, centrally symmetric convex polyhedron, with several faces carrying each number (opposite faces always share one), whose momentum-free odds for the numbers are exactly P. In particular 2d6. | S's question, settled for the momentum-free model. Central symmetry means uniform density works (no ballast) and the number can be read off the top. | Baktash et al. optimise numerically and give no existence proof. I did not find one stated. The proof is short, so somebody may well have noticed it. |
| D | *Energy confinement.* For any contact law that never adds energy, the die stays in the part of the sphere reachable at its launch energy. So the true odds differ from the momentum-free odds by at most the chance that this part holds two or more faces. | The only guarantee that needs no friction or bounce model. It is also the simulator's stopping rule. | Folklore (energy landscapes, "capture regions"). The bound may not be written down. |
| E | *No shape has launch-independent odds.* Follows from D: launches at rest inside the wells give any odds you like. | Says which kind of assumption is needed: about the launch, not the shape. | Obvious once D is said. |
| F | *Planar rolling sieve.* A polygon with corners on a circle, rolling without bounce, is caught by a face of momentum-free odds p only if the energy left over from the previous edge lies in a window of size about p^4. | Explains why momentum hits rare faces hardest, as a power law, in a case that is exact. | The window per edge is the rimless-wheel argument (McGeer). The p^4 comparison is in our 12-11 report as a scaling, unproved. |

Aim: B, C, D complete. F if time allows. A is needed by C.

Definition choices a reader should check:

- The roll is written as a curve x(t) in space, not on the sphere, with x' = -(the contact point nearest the centre). Its direction
  x/|x| then moves by steepest descent of h, only with a different clock. All contact points have the same component along x, so
  "nearest the centre" and "steepest" pick the same point.
- "Uniform launch" is the uniform measure on the sphere of directions.
- "Stable" is dynamic: every start close enough rolls back.

**Outcome (same night).** S and both outside reviewers preferred new theory to formalizing A to E, so only a stronger form of F was
proved: see `README.md`. For C, `sim/dice.py` builds the double pyramid and the exact momentum-free solver gives 1.00, 2.00, ...
6.00, ... 1.00 in 36. Astra (gpt-6.3) found a leaner form: a prism with two faces per number for n >= 3 numbers. Its proof sketch is
unchecked here.
