[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/LilyxDity/knapsack-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/LilyxDity/knapsack-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

# 0/1 Knapsack Blitz — exact solver

A Python 3.13 (standard library only) exact 0/1 knapsack solver for
make.fun's "0/1 Knapsack Blitz: Fastest Solver Wins" bounty. It reads
one batch file from `/input/<id>.in` — a first line `T`, then per case
`N W` followed by `N` lines of `weight value` — and writes one optimal
total value per line to `/output/<id>.out`. Every answer is the exact
optimum; entries that pass every hidden case are ranked by CPU time.

## Algorithm

Every contest case meets at least one of four bounds (`n·W ≤ 2·10⁶`,
`n·total_value ≤ 2·10⁶`, `n ≤ 30`, or everything fits), and the solver
dispatches per case to the method that is fast under the bound met:

- **Everything fits** — the answer is the total value.
- **Weight-class pruning** — at most `W//w` items of weight `w` can be
  taken, so only that many of the highest values survive (this
  collapses the `N=20000, W=60` shape from 20,000 items to ~261).
- **Duplicate bundling** — binary splitting of equal `(w, v)` pairs.
- **Branch and bound** — depth-first search with the fractional
  (LP) knapsack bound over an exactly sorted efficiency order
  (float pre-sort plus exact adjacent-swap passes). A short node
  budget runs first: with a strong bound it finishes almost every
  uncorrelated case in a few thousand nodes.
- **Packed SWAR capacity DP** — one bigint holds the best value for
  every capacity in narrow fields (width from the value sum, plus a
  guard bit); each item is one shift, one packed add, and a
  guard-bit field-wise max. This is the fast route for correlated
  cases where the LP bound is weak.
- **SWAR value DP** — minimum weight per value, same guard-bit trick
  mirrored, for the small-values bound.
- **Core reduction** — reduced-cost fixing against the LP bound in
  exact integer arithmetic; only the unfixed core is solved exactly.
- **Meet in the middle** — packed subsets with a Pareto-pruned right
  half and binary search, for `n ≤ 30` with huge weights.
- **Pareto frontier DP** — exact fallback merging nondominated
  (weight, value) frontiers.

All methods are exact and deterministic; the dispatch order is tuned
on the public practice test and on synthetic cases shaped like the
hidden ones. Local timings (this machine): practice test ~6 ms,
20,000-item `W=60` case ~11 ms, correlated `N=150, W=8000` case
~15 ms, `n=30` meet-in-the-middle cases ~30 ms each.

## Verification

- All 4 public examples reproduce the reference outputs byte for
  byte, twice, run as an unprivileged user.
- 800 randomized cases checked against brute force and an
  independent DP reference: 0 failures, including edge shapes
  (`N=0`, `W=0`, zero values, items heavier than `W`, `W=10¹⁸`,
  weights of `10¹²`, duplicate items, correlated `v = w + 800`).
