#!/bin/sh
# Every condition in results/launch-memory/plan.md. Finished files are skipped, so it can resume.
# About three hours on 4 CPUs.
cd "$(dirname "$0")/.." || exit 1
run() { uv run --extra sim python sim/launch_memory.py run "$@" || exit 1; }
for e in 0.39 0.57 0.74; do
  for arm in spin slide; do run --engine mujoco --arm $arm --e $e --dt 1.25e-4 --n 50000; done
  run --arm drop --e $e --dt 1e-4 --n 20000
done
for seed in 1 2; do
  for e in 0.39 0.57 0.74; do
    for arm in spin slide; do run --arm $arm --e $e --dt 1e-4 --seed $seed; done
  done
done
for e in 0.39 0.57 0.74; do
  for arm in top tumble; do run --arm $arm --e $e --dt 1e-4; done
done
for e in 0.39 0.57 0.74; do
  for arm in spin slide; do run --engine mujoco --arm $arm --e $e --dt 6.25e-5 --n 50000; done
done
for seed in 1 2; do
  for e in 0.39 0.57 0.74; do
    for arm in spin slide; do run --arm $arm --e $e --dt 5e-5 --seed $seed; done
  done
done
for seed in 3 4 5; do
  for e in 0.39 0.57 0.74; do
    for arm in spin slide; do run --arm $arm --e $e --dt 1e-4 --seed $seed; done
  done
done
for arm in top tumble slide; do run --engine mujoco --arm $arm --e 0.39 --dt 1.25e-4 --n 50000 --torsion 2e-4; done
run --engine mujoco --arm top --e 0.39 --dt 1.25e-4 --n 50000
for e in 0.57 0.39 0.74; do run --arm top --e $e --dt 5e-5; done
