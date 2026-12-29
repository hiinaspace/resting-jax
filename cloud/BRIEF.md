# Settle the 2d6 gap against the paper authors' code

For an agent on a fresh Linux machine. Read the Validation section of `README.md` first.

For the hendecahedron 2d6 die, this library differs from the paper's published prediction by 0.0101 on the 4 and 10 faces. The README guesses that the published STL is not quite the shape the prediction was computed for, and says that running the authors' code on that STL would settle it. Do that.

## Steps

1. Build https://github.com/hbaktash/resting-rigid-bodies at `659006d`, without Polyscope, following its README. Record any change the build needed. It is third-party code: keep it outside this repository and commit none of it.
2. Check both programs on a shape with a known answer (a cube) and on the three binomial prisms, where the published numbers already agree.
3. Get the published STL and the published predictions. `scripts/validate_paper.py` names both downloads. If that host is blocked, say so and use only step 4.
4. Run both programs on the same shapes: the published STL, and `examples/2D6_hendecahedron_V1` and `V2` in the authors' repository (`hendecahedron.obj` and `opt_test.obj`, with their `final_normal_probs.json`). Match faces by normal direction, not only by rank.
5. Say which explanation the numbers support: a different shape, a different method, or neither. Give the largest difference per shape. Check that both programs use the same centre of mass and merge faces the same way before you blame either cause. An inconclusive answer is fine if the evidence is inconclusive.

## Done when

- `scripts/compare_authors.py` reproduces the table, given the paths to the authors' binary and data as arguments. It downloads nothing by itself.
- The README's paragraph about the 2d6 row states what was found, with the authors' commit. If nothing was settled, leave the paragraph alone.
- No STL, CSV, OBJ or JSON from the authors is committed.
- `uv run pytest` passes, or fails exactly as on `main`. Don't change the model in `src/`: if you find a bug there, report it.

Everything runs on the CPU.

## Working rules

- This is one task on one machine: start no other sessions or subagents. Aim to finish within an hour; at 90 minutes, push what works and report.
- Start your work from `origin/main`, not from the branch this brief is on, and leave this file out of your commits.
- Push early and after each working step, to the branch this session was given (never `main`). Anything unpushed is lost when the machine goes away. Don't open a pull request.
- Commit as `Hiina <hiina@hiina.space>` (set `user.name` and `user.email` in this clone), and end each message with `Assisted-by: Claude:<your model id>`. No `Signed-off-by`.
- If the network policy blocks something, report the host and what it was for. Don't work around the policy.

## Report, in the final message

1. The branch and commit, and what changed in two or three sentences.
2. The exact check commands and their results, including checks that failed or were skipped, and why.
3. About the machine: minutes from start to the first passing test run, total minutes, what had to be installed, hosts that were blocked, peak disk use.
4. What was not checked.
