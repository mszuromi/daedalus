#### Phase J at k >= 3: compiled, shared per-ordering programs and the Wick permutations of a call evaluated together

The state-space route builds one program for each order of a subset's external times. Each program used to be a
graph of Python objects (`_Fire`, `_Segment`). One-field cubic k = 4 at two loops held about 12 million of them per
evaluation point, about 13 GB, and the memory pre-pass did not count them. They also formed reference cycles, so a
second call in the same process doubled the peak.

- **Programs.** A program is now a tuple of references to segments and events that every order of the subset
  reaching them shares: one segment per set of blocks and slots passed, one event per source and slots passed.
  Firings are kept as index arrays, and `_Fire` objects are built only when a matrix-free or legacy path asks for
  them. Segments and events reference the subset's edge data, not the subset, so a subset and its programs form no
  reference cycle.
- **Scalar subsets.** When every edge of a subset is a scalar entry, its programs run on flat arrays. An event is a
  gather followed by a left-to-right product of its operands. A segment's dense generator is assembled from
  per-edge numbers. Both use the same arithmetic as the einsum firings, so the values are bit-identical.
- **Wick permutations.** At least `PERM_BATCH_MIN` (3) permutations of one call of a scalar subset run together
  (`SubsetSS.evaluate_perms`, through `_light.diagram_sum`):
  - a state reached by the same events over the same segment lengths is computed once;
  - an event fires all the states it serves at once;
  - the Taylor actions of one level advance together, stacked by step count, one batched product per term.

  Each column keeps its own Taylor order, scaling and stopping test. The matrix products round within a few ulp of
  the matrix-vector ones: the largest difference measured on the cubic runs below is 5.5e-15 relative, and with the
  batching off (`PERM_BATCH_MIN = 0`) every value is bit-identical to the previous release. The sum is still formed
  in the order permutation, then subset.
- **Program cache.** Compiled programs are kept across calls up to `PROGRAM_CACHE_BYTES` (512 MiB) over all
  subsets. A subset compiled after the cap is reached drops its programs once its evaluation is done. Unlike an LRU
  on a cyclic pass over the diagrams, this keeps the subsets compiled first for the next point.
  `statespace.release_programs()` drops them all.
- **Memory pre-pass.** At k >= 3 the pre-pass now charges the compiled programs: `PROGRAM_BYTES_PER_DOWNSET` x k
  per downset of each subset's DAG (an exact count), summed, at most the cap, plus the largest diagram's.
  `result['phase_j_memory']` reports them as `ss_program_bytes` and `ss_program_max_bytes`. Evaluate-and-discard's
  held bytes include the largest diagram's programs.

Measured on one-field cubic (`-mu x - eps x^3 + h`) with two points per call. Evaluation time is per call. The peak
footprint is the process's phys_footprint after one call, and after a second call in the same process:

| run | diagrams | evaluation before | evaluation after | peak before (1 / 2 calls) | peak after (1 / 2 calls) |
|---|---|---|---|---|---|
| k = 3, ℓ = 2 | 562 | 2.7 s | 1.2 s | 0.64 / 0.71 GB | 0.53 / 0.60 GB |
| k = 4, ℓ = 1 | 94 | 2.3 s | 0.4 s | 0.60 / 0.72 GB | 0.49 / 0.51 GB |
| k = 4, ℓ = 2 | 4 352 | 238 s | 27 s | 13.2 / 23.9 GB | 1.96 / 2.19 GB |
| k = 5, ℓ = 1 | 489 | 156 s | 6.7 s | 8.0 / 15.2 GB | 0.72 / 0.97 GB |
| k = 5, ℓ = 2, one point | 32 610 | out of memory (~800 GB extrapolated) | 512 s, plus 195 s to build the diagrams | – | 12.6 GB |

At k = 5, ℓ = 2 the peak is set by diagram typing, not Phase J: evaluation runs at 9.1 GB.

k = 2 is unchanged. Over six models (O(2) and O(4) at two loops, a driven O(2), cubic at two loops, the coloured
two-field model, a hard delay at Padé 16), the median of 10 warm runs per model moved by between −6.0 % and
+1.1 %, with C(τ) identical.
