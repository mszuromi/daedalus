#### Diagrams that are exactly 0 at the saddle leave the run before classification

Expanding about the mean-field saddle keeps vertices whose coefficient is proportional to a saddle value, such as
`2*g*ystar`. When that value is 0, every typed diagram with such a vertex is exactly 0. These diagrams used to be
classified one by one (an automorphism group each), walked by the Phase J memory pre-pass, and only then dropped
at Phase J's zero-prefactor exit. On a two-field model with a saddle at the origin, nearly all diagrams are of this
kind. Example: `dx = (-x - g x y^2) dt + noise`, `dy = (-1.01 y - g x^2 y) dt + noise`, k = 2, two loops. Only 600
of its 250,231 typed diagrams can be nonzero.

`compute_cumulants` now drops these diagrams before the classification stage. A diagram is dropped only when all
of the following hold:
- one of its vertex coefficients is 0 by its structure once the parameters whose value is exactly 0 are set to 0
  (a factor, a positive power, or a sum whose every term is 0). There is no floating-point threshold, and a
  cancellation between nonzero values never counts;
- the product of its coefficients passes the zero exit's own test;
- the other conditions of the zero exit hold.

Phase J would have returned exactly 0 for each such diagram, so **every value is unchanged, bit for bit**:
`C_tau`, the per-loop-order values, and each diagram's contribution.
- On the model above, a two-loop call goes from 77–99 s to about 7.6 s. Classification goes from 40–47 s to
  2.3 s, Phase J from 32 s to 0.4 s.
- `result['diagrams']` and `kernel_groups` still list every diagram, in the same order. A dropped diagram's
  `classify`, `combined_prefactor` and `multiplicity` are computed when first read, so readers of the records
  (the symbolic route, the reports, `export_tikz`) see what they saw before.
- `phase_j_by_ell[ell]['groups']` keeps one entry per diagram. A dropped one has the zero exit's contribution,
  and `eval_per_diagram_batch` gives its column. Per-diagram indices (`kernel_id`, the δ records'
  `diagram_index`) still number the records of that ell.
- Under evaluate-and-discard (`discard=True`, or `'auto'` once it switches on), a dropped diagram's callable is
  released, as the zero exit's was, and the discard counts include it. A loop order whose diagrams are all 0
  keeps one of them in Phase J, so its result behaves as before, including the refusal off the evaluated points.
- `result['phase_j_engine']['zero_diagrams_dropped']` counts the dropped diagrams per loop order.
- The memory pre-pass (`result['phase_j_memory']`) no longer charges the dropped diagrams, which build nothing.
  Its `n_diagrams`, byte counts and worst-diagram index now cover the diagrams Phase J integrates, and it
  reports `n_zero_dropped`.
- A run with no parameter equal to 0, such as a nonzero saddle, drops nothing. So does a run with a
  `_SUBSET_HOOK` installed.
