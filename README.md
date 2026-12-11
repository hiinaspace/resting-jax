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

## Model

Only the convex hull vertices `v` and the centre of mass `c` matter. For a down-direction `g`
the height of the centre of mass is `h(g) = max_v (v - c) . g`, and the body rolls by steepest
descent of `h` over the unit sphere until it settles on a stable face normal. Steps are a fixed
angle along the spherical gradient. On an edge they chatter between the two vertices, which
averages to pivoting about the edge.

## Use

```bash
uv run resting-jax probs die.stl                 # CPU
uv run --extra cuda resting-jax probs die.stl    # NVIDIA GPU
```

```python
from resting_jax.forward import face_probs, face_probs_batch, fib_sphere
from resting_jax.shapes import body_from_mesh, slab_polytope
from resting_jax.optimize import cma_design
```

- `face_probs_batch` scores a batch of padded shapes in one call.
- `slab_polytope(normals, offsets)` builds centrally symmetric polytopes. Their parallel faces
  are equally likely by symmetry, which makes dice that read face-up.
- `cma_design(make_body, loss, x0)` runs CMA-ES, scoring each generation in one batch.
- `examples/top_reading_2d6.py` designs a 12-face die with 2d6 odds that reads face-up.

## Validation

Against the authors' own model predictions for their printed dice (from the paper's
supplementary data; the STLs and CSVs are not redistributed here), 200k samples per shape:

| Die | Max abs. difference | Time on an RTX 4090 |
|---|---|---|
| Binomial, 3 coins | 0.0001 | 82 ms |
| Binomial, 4 coins | 0.0002 | 86 ms |
| Binomial, 2 coins | 0.0053 (leak onto the pointed caps) | 74 ms |
| 2d6 hendecahedron | 0.0101 (the 4 and 10 faces) | 89 ms |

The 2d6 gap is not understood yet. A separate numpy version of the same flow gives the same
numbers, so it is a difference between this sampled flow and the authors' exact method, not a
porting error. Run `scripts/validate_paper.py` to reproduce.

## Licence and credit

MIT. The model and the dice designs are the paper authors'. Please cite their paper if you use
this.
