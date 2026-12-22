#### Field-axis evaluator for multi-field models (opt-in, standalone)

New module `daedalus.engine.integration.time_domain.field_axis`. It computes the stationary connected cumulant of a
multi-field model without enumerating field typings. Nothing in the package calls it, and `compute_cumulants` and
its defaults are unchanged.

**Why.** The typed pipeline expands every prediagram into all of its typed diagrams. When the saddle is nonzero in
every component, nothing is pruned and the number of typed diagrams grows as the number of fields to the power of
the number of half-edges.

**What it does.** `field_axis_cumulants(model, k, max_ell, external_fields, tau_grid=..., points=...)` integrates
each untyped prediagram once:
- **Edges** carry the whole propagator matrix, through the state of the model's realization
  `G(t) = C exp(At) B`. The state per edge is the realization order, not that order times the number of fields.
- **Vertices** carry the sum over all vertex types of their bidegree, with the Wick leg factorials included.
- **Weights.** Each prediagram is weighted by `1/|Aut(P)|`, its automorphism order with the leaves free, and
  summed over all assignments of external positions to leaves. By two orbit–stabiliser steps, this equals the typed
  rule: the factor `prod n! / |Aut_fixed|`, the field-only deduplication, and the external mapping sum divided by
  `|Aut_free| / |Aut_fixed|`.
- **Integration.** The downset sweep of the state-space engine runs on the realization's complex Schur form. A
  stationary solve is an exact triangular back-substitution. Segments between external times use
  `expm_multiply` on a sparse generator. Prediagrams whose every field assignment hits a structurally zero vertex
  tensor or propagator entry are skipped exactly.

**Scope.**
- Supported: stationary cumulants of physical fields; white sources with numeric coefficients.
- Refused, with `FieldAxisUnsupported`: time-dependent parameters, conductance or delay kernels, non-local cumulant
  sources, `Conv` vertices, a δ part in the propagator, and response external fields.
- The model's stages (expansion, propagator, saddle, poles) come from a `compute_cumulants` call at `max_ell=0`
  inside `stage_memo()`. The vertex types, saddle and propagator are therefore those of the typed path.

**Agreement with `compute_cumulants`.** Relative to the largest value of each loop order, at five values of τ, and
per prediagram unless stated:

| model (k = 2) | loop orders | typed diagrams | typed wall | field-axis wall (cold / warm) | largest difference |
|---|---|---|---|---|---|
| O(N) cubic, N = 2, drive on every component | ≤ 2 | 804,996 | 2,817 s (`discard=True`) | 3.2 s / 1.2 s | 9.4e-14, per loop order only (a `discard` run keeps no per-diagram callables) |
| same, N = 4 | ≤ 1 | 50,828 | 74 s (4 workers) | 2.7 s cold | 1.9e-14 |
| same, N = 4, drive on x0 only | ≤ 2 | 839 | 4.9 s | 4.2 s cold | 1.8e-15 |
| same, N = 4, drive on x0 and x1 | ≤ 1 | 1,274 | 5.0 s (4 workers) | 2.8 s cold | 2.9e-15 |
| two cubic fields with OU-coloured, correlated noise (4 realization states) | ≤ 2 | 69,612 | 191 s (4 workers) | 4.0 s cold | 3.3e-14 (total), 4.7e-15 (per prediagram) |

O(N) cubic with N = 4 at two loops:
- with the drive on every component, the typed path stops in type assignment above 40 GB;
- with the drive on x0 and x1, it types 1.94 million diagrams and stops at the 25.8 GB memory guard.

With the drive on every component, the field axis:
- takes 4.9 s cold (2.9 s warm), with a peak footprint of 0.48 GB;
- covers 66 live prediagrams, with stationary states of up to 4,096 entries.

The new tests in `tests/test_field_axis.py` compare the two paths at k = 2, `ell <= 1`. The models are a
non-symmetric two-field realization, a rotation (complex eigenvalues), a Jordan block at the saddle (defective), and
two fields with coloured, correlated noise (four states, a double eigenvalue). k = 3 is tested at points: tree level
on the rotation, and one loop on the Jordan-block model, whose typed reference stays under 0.5 GB. All of these run
in the default suite.
