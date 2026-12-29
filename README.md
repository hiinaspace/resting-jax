# resting-jax

Batched, GPU-friendly JAX implementation of the forward model from
[*Putting Rigid Bodies to Rest*](https://hbaktash.github.io/projects/putting-rigid-bodies-to-rest/)
(Baktash, Sharp, Zhou, Crane and Jacobson, SIGGRAPH 2025): the probability that a rigid body,
dropped in a uniformly random orientation and rolling without momentum, comes to rest on each
of its faces. It is meant for inverse design with black-box optimisers such as CMA-ES, where
you want to score a whole population of candidate shapes at once.

This is an independent reimplementation, not a port of the authors' code. Their
[C++ implementation](https://github.com/hbaktash/resting-rigid-bodies) traces the basin
boundaries on the sphere exactly and has gradient-based inverse design. This one integrates
the rolling flow for a stratified set of start directions. Every sample is independent, so it
vectorises over samples and over shapes.

Like the paper's model, it ignores momentum and bouncing. Real dice deviate from it: in the
paper's own 626 rolls of its 2d6 die, a 2 came up 1.9% of the time against 3.3% predicted.

## Model

Only the convex hull vertices `v` and the centre of mass `c` matter. For a down-direction `g`
the height of the centre of mass is `h(g) = max_v (v - c) . g`, and the body rolls by steepest
descent of `h` over the unit sphere until it settles on a stable face normal.

- Steps are a fixed angle along the spherical gradient. On an edge they chatter between the
  two vertices, which averages to pivoting about the edge. Near a stable face normal a step is
  capped at 5% of the angle to it, so chatter cannot throw a sample over a narrow stability
  margin into the neighbouring face.
- Faces are classified on the host: a face is stable when the centre of mass projects inside
  it. Chatter makes little progress off a barely-unstable face, so samples that run out of
  steps there are forwarded to the stable face it rolls onto (`roll_on_map`). Unstable faces
  always get probability 0.
- Two diagnostics come back with the probabilities. `far` is the fraction of samples not
  within 5° of any face normal when the steps ran out; their mass goes to the nearest face. A
  large value means the step schedule is too short for the shape. `forwarded` is the fraction
  whose nearest face was unstable and whose mass was moved on through `roll_on_map`; it is
  normal for shapes with unstable faces. `FAST_SCHEDULE` is for quick checks: watch `far`.
- `body.margin` is how far (radians) each stable face can tilt before it tips. Faces stable by
  less than `MIN_RELIABLE_MARGIN` (0.02 rad) are resolved only approximately: on a cube whose
  COM sits 1e-3 rad inside four faces, the default schedule gives those faces 0.104 each
  against 0.109 from a slow reference. The CLI warns about such faces; check them with a
  longer, finer schedule.

## Use

```bash
uv run resting-jax probs die.stl                 # CPU
uv run --extra cuda resting-jax probs die.stl    # NVIDIA GPU
```

```python
from resting_jax import body_from_mesh, resting_probs, slab_polytope, cma_design
```

- `resting_probs(body)` returns per-face probabilities, `far` and `forwarded`.
- `face_probs_batch` with `pad_bodies` scores a batch of shapes in one call.
- `slab_polytope(normals, offsets)` builds centrally symmetric polytopes. Their parallel faces
  are equally likely by symmetry, which makes dice that read face-up.
- `cma_design(make_body, loss, x0)` runs CMA-ES, scoring each generation in one batch.
- `examples/top_reading_2d6.py` designs a 12-face die with 2d6 odds that reads face-up: each
  face is labelled with its parallel partner's outcome. It converges in about 60 generations
  to within about 0.01/36 per face, which is the sampling noise of the check.

## Validation

Against the authors' own model predictions for their printed dice (the `Ours` column of the
paper's supplementary data; the STLs and CSVs are not redistributed here). 200k samples per
shape. Probabilities are sorted and matched by rank, with the shorter list zero-padded.

| Die | Max abs. difference | Far / forwarded | Smallest margin | Time on an RTX 4090 |
|---|---|---|---|---|
| Binomial, 2 coins | 0.0000 | 2.9% / 0.53% | 0.66 rad | 126 ms |
| Binomial, 3 coins | 0.0001 | 0.003% / 0 | 0.41 rad | 157 ms |
| Binomial, 4 coins | 0.0002 | 0.003% / 0 | 0.24 rad | 185 ms |
| 2d6 hendecahedron | 0.0101 (the 4 and 10 faces) | 0.002% / 0 | 0.22 rad | 159 ms |

The 2-coin die's far samples are slow movers on the long arcs off its two barely-unstable
caps; they are assigned to the nearest face and forwarded from there, and the result matches
a 10× longer run to 1e-4.

About the 2d6 row: the gap comes from the shape, not the method, as far as the released code shows.
The authors' own code (commit
[`659006d`](https://github.com/hbaktash/resting-rigid-bodies/tree/659006d)) agrees with
resting-jax on that STL to within 2e-4 per face, and differs from the published prediction by the
same 0.0101 on the 4 and 10 faces. Both programs use the same centre of mass and find the same
stable faces, and they also agree to within 3e-4 on a cube, the three prisms and the authors' own
hendecahedron meshes. The shape behind the published numbers was not found: the two optimised
hendecahedra in the authors' repository miss them by about 0.006. That the paper used an earlier
version of the code cannot be ruled out. Run `scripts/validate_paper.py` to reproduce the table,
and `scripts/compare_authors.py` for the comparison with the authors' code.

## Licence and credit

MIT. The model and the dice designs are the paper authors'. Please cite their paper if you use
this.
