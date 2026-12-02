# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Krwanz/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Krwanz/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the [Build the best nonogram solver bounty](https://make.fun/c/nonogram-solver-01-run-20261202) on make.fun. One program, `main.ts`, answers all 10 instances of a set in a single run.

## How it works

Two deterministic engines, no clock, no randomness:

1. **Exact search** — line solving by dynamic programming over block
   placements, propagation to a fixed point, then depth-first search with
   probing: every unknown cell is tried both ways, values that contradict
   are ruled out, and the cells all surviving trials agree on are forced.
   Fast and complete on small and mid-size puzzles.
2. **Local search** — row-placement coordinate descent. The state always
   satisfies every row clue; its cost is the sum over columns of the
   minimum flips needed to satisfy the column clue. One row at a time is
   re-placed with the placement that minimises the exact new total cost
   (per-cell column costs from a forward-backward min-flips DP), with
   deterministic kicks when the descent stalls. This is the only shot at
   the large random puzzles, where line solving alone leaves almost every
   cell unknown.

Small puzzles run the exact search first; mid-size puzzles run it with a
larger work budget; large puzzles run the local search. Every claimed
solution is verified clue by clue before it is written out.

## Practice result

Score **600,000 / 1,000,000** on the kit's practice set (6 of 10 instances
solved exactly; the four 60–70 puzzles stay unsolved), deterministic
across runs, about 21 seconds wall for the whole set.
