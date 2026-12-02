# nonogram-solver-01-run-20261202

A nonogram solver for make.fun's "Build the best nonogram solver, 2 December
2026" bounty. Node 22, standard library only, no dependencies, no network, no
clock, no randomness — fully deterministic.

## What it does

`main.ts` reads 10 nonogram puzzles (`/input/i001..i010/puzzle.txt`, block
lengths for every row then every column) and writes a grid satisfying every
clue for each to `/output/<id>/solution.txt` (`#` filled, `.` empty, one line
per row). The whole set runs in ~10 seconds on one CPU, far inside the
60-second budget, and two runs produce byte-identical output.

## How it works

A from-scratch implementation of the classic nonogram pipeline — exact line
solving, propagation, probing, belief propagation and depth-first search —
written directly from the algorithms (no kit code copied into the entry):

- **Exact line solver (DP)** — for one row or column against its clue, a
  forward/backward dynamic program over block placements finds every cell
  that is the same in all consistent placements; a line with no consistent
  placement is a contradiction.
- **Propagation to a fixpoint** — dirty rows/columns are re-solved until
  nothing changes; only the changed cell's row and column restart after a
  branch, so each search node costs a handful of line solves.
- **Full probing** — at the root, every unknown cell is tried both ways with
  propagation; a value that contradicts is ruled out and cells both trials
  agree on are forced. Deterministic work budgets cap the cost.
- **Belief propagation (loopy BP)** — each row/column factor sends marginal
  probabilities to its cells through a weighted forward/backward DP over
  placements; beliefs are iterated to convergence and used to order the
  search: branch on the most biased unknown cell, trying its likelier value
  first.
- **Budgeted DFS** — depth-first search over the BP-ordered cells with
  deterministic node and work budgets, so a puzzle the search cannot finish
  still gets a format-valid answer instead of eating the whole wall budget.

Every run always writes 10 format-valid `solution.txt` files: a puzzle the
search could not finish is answered with its line-solved partial grid
(unknowns written empty), which keeps the entry's `passed` at 1 even when
that instance scores 0.

## Results (local, practice set)

- Practice set: **1,000,000 / 1,000,000 (10/10)** in ~9 s.
- House baseline (line-guess 1.0.0) on the same set: 200,000 (2/10).
- Three freshly drawn sets (other drand rounds, same generator): 700,000,
  600,000 and 800,000 — every instance format-valid.
