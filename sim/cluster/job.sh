#!/bin/sh
# cluster entry point: only what sim/dice.py needs, not jax
export PYTHONUNBUFFERED=1
exec uv run -q --no-project --python 3.13 --with 'numpy,scipy,mujoco==4.1.0,cma,trimesh,matplotlib' python "$@"
