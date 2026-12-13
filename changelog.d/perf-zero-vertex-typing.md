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

What changes in the result (the new keyword `prune_zero_vertices=True` is the default):
- `result['diagrams']`, `kernel_groups` and `phase_j_by_ell[ell]['groups']` hold only the diagrams that were
  built. Every per-diagram index refers to that list: `kernel_id`, the δ records' `diagram_index`,
  `skipped_kernel_ids`, the memory pre-pass's worst diagram, and the columns of `eval_per_diagram_batch`. The
  discard counts cover the built diagrams only.
- A loop order whose every diagram is 0 now has no diagrams. `phase_j_by_ell[ell]` is `None` and its value is the
  exact 0 at every point. Under evaluate-and-discard that is also true off the evaluated points, where the full run
  refused.
- `result['zero_vertex_types']` lists the types that were left out, and `result['phase_j_engine']['zero_vertex_types']`
  gives them as text. The number of diagrams left out per loop order is not known, because those diagrams were never
  built.
- These runs have their own typed-diagram cache file: its name ends in `_zx` and a digest of the excluded types. A
  run that leaves nothing out keeps the old name and the old files.
- `prune_zero_vertices=False` types every diagram and gives the previous records: the zero diagrams are classified
  on first read and have a zero contribution.
- `symbolic_cumulant` computes its own reference with `prune_zero_vertices=False`. It refuses a supplied `result=`
  that left types out when a name whose value is 0 there stays symbolic, for example `saddle='symbol'` at a zero
  saddle; the reason is `pruned_reference`.
- Spatial runs are unchanged.

| run (cold = empty typed-diagram cache) | before | after |
|---|---|---|
| see the pull request for the measured table | | |
