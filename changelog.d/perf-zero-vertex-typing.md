#### Diagrams that use a vertex type that is 0 at the saddle are never built

The previous change dropped the diagrams that are exactly 0 at the saddle before classification, but they were
still typed, cached, loaded and filtered one by one. On a model whose saddle is at the origin, that was 85–90 % of
a two-loop run. The O(N) quartic model with N = 4 at two loops could not run at all: the memory guard stopped it
during type assignment, at 29.2 million typed diagrams.

`compute_cumulants` now finds, before typing, the vertex and source types whose coefficient is 0 by its structure
once the parameters whose value is exactly 0 are set to 0. Example: `2*g*ystar` at `ystar = 0`. It then types
the diagrams without those types. A typed diagram assigns one type to each vertex, so this builds exactly the
diagrams that use none of them, in the same order, with the same class representatives and multiplicities.
**Every value is unchanged, bit for bit.**

The rule is the one the per-diagram drop uses, and it is conservative. Nothing is left out when:
- any type of the model is a conductance vertex, or a noise source with cumulants;
- any type has a time-dependent parameter, or a symbol without a value;
- the run is symbolic, or a subset hook is installed;
- the diagrams' coefficients could overflow.

Multiplicative noise counts: `2*D*s*xstar` multiplying `x~^2 dx`, and a noise source proportional to `xstar^2`,
are left out at `xstar = 0`.

Propagator entries get the same treatment. Phase J never builds a subset for a diagram whose edge sits on an entry
with exactly zero residues, no `omega` in its `G_ft` entry, and a δ coefficient of exactly 0. Typing therefore
assigns no edge to such an entry. An example is an off-diagonal `G_xy` proportional to `xstar*ystar` at a zero
saddle. The test is the one `integrate_diagram` applies, now shared, except that its `1e-15` δ threshold never
decides the typing. An entry skipped only by that threshold stays typed and is reported in
`result['phase_j_engine']['zero_propagator_entries_threshold_only']`.

What changes in the result (the new keyword `prune_zero_vertices=True` is the default):
- `result['diagrams']`, `kernel_groups` and `phase_j_by_ell[ell]['groups']` hold only the diagrams that were
  built. Every per-diagram index refers to that list: `kernel_id`, the δ records' `diagram_index`,
  `skipped_kernel_ids`, the memory pre-pass's worst diagram, and the columns of `eval_per_diagram_batch`. The
  discard counts cover the built diagrams only.
- A loop order whose every diagram is 0 now has no diagrams. `phase_j_by_ell[ell]` is `None` and its value is the
  exact 0 at every point. Under evaluate-and-discard that is also true off the evaluated points, where the full run
  refused.
- `result['zero_vertex_types']` lists the types that were left out, and `result['zero_propagator_entries']` the
  entries (physical row, response column). `result['phase_j_engine']` gives both as text. The number of diagrams
  left out per loop order is not known, because those diagrams were never built.
- These runs have their own typed-diagram cache file: its name ends in `_zx` and a digest of the excluded types and
  entries. A run that leaves nothing out keeps the old name and the old files.
- `prune_zero_vertices=False` types every diagram and gives the previous records: the zero diagrams are classified
  on first read and have a zero contribution.
- `symbolic_cumulant` computes its own reference with `prune_zero_vertices=False`. It refuses a supplied `result=`
  that left types or entries out when a name whose value is 0 there stays symbolic, for example
  `saddle='symbol'` at a zero saddle; the reason is `pruned_reference`.
- Spatial runs are unchanged.

Measured with `k = 2`, `ell <= 2`, the two external legs on the first field, one process per run, and the memory
budget set to 25.7 GB for every version. Cold means no typed-diagram cache. Times are for `compute_cumulants`
alone; peak footprint is for the whole process.

| model | before (cold / warm) | after (cold / warm) | diagrams before → after | peak footprint before → after |
|---|---|---|---|---|
| two-field `x y^2` / `x^2 y` | 92 s / 77 s | 2.0 s / 0.6 s | 250,231 → 8 | 2.2 GB → 0.47 GB |
| O(N) quartic, N = 2 | 264 s / 220 s | 2.0 s / 0.7 s | 804,996 → 19 | 5.6 GB → 0.48 GB |
| O(N) quartic, N = 4 | stopped in type assignment above 40 GB | 3.2 s / 1.1 s | — → 58 | > 40 GB → 0.61 GB |

The values match the previous release bit for bit on the first two models. The O(N) N = 4 model at two loops
could not run before.
