#### Faster stationary states on the state-space route

The state-space route's stationary states `X_J = (-M_J)^{-1} sum_v F_v X_{J-v}` are now computed in two cheaper
ways. Values change only at rounding level.

- **A structured resolvent solve.** `M_J` is the Kronecker sum of the active edges' generators. It is now solved
  by an exact per-axis back substitution in the per-edge triangular (Schur) bases. The solve back-substitutes
  over the leading axes one index at a time, and each remaining block is one LAPACK `?trsyl` triangular Sylvester
  solve over two groups of axes. It takes about `N (N_A + N_B)` flops and builds nothing `N x N`.
  - This replaces the dense per-pattern operators used up to 256 entries. Those operators were cached in an LRU
    and rebuilt when evicted.
  - It also replaces the `1 + sum(n_e - 1)` Jacobi sweeps used beyond 256 entries.
  - The structured solve is faster than the cached dense one at every size measured, so no dense path is kept.
  - The shifted solves of the C0 output take the same path. Refinement, the residual behind the error estimate,
    and the counters are unchanged.
- **Factorised disconnected downsets.** Some downsets split into parts that no edge joins. Such a downset's state
  is now built as the tensor product of its parts' states, which is exact, instead of being solved for. Its
  residual for the error estimate is the sum of the parts' residuals. The new counter `ss_stationary_factored`
  counts these downsets.

Measured warm times on frontier runs: Hawkes with a delayed alpha kernel (k = 2, one loop) went from 204 s to
57 s. See the pull request for the coloured-noise, O(4) and cubic k = 4 runs. Small models are unchanged or
faster.
