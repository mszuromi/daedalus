#### Memory budget: the default cap scales with RAM

With `PHASE_J_MEM_BUDGET_GB` / `SPATIAL_MEM_BUDGET_GB` unset, the default budget is still
`min(cap, 0.6 x RAM - what this process holds)`, with the same floor of `max(0.5 GB, 10 % of RAM)`. The cap
used to be a fixed 6 GB. It is now `max(6 GB, RAM / 4)`:
- unchanged up to 24 GB of RAM (including the 16 GB CI runners);
- 16 GB on a 64 GB machine and 24 GB on a 96 GB machine.

Previously, a 96 GB machine refused the shipped cell (k=2, ell=4) at the default budget: its prediagram records
need ~13.4 GB. It now runs without setting a variable. The same applies to (k=5, ell=2) and to two-loop spatial
chambers of 9-13 GB on machines with at least ~52 GB of RAM. An explicit budget is still used as given. Parallel
workers still share the run's one budget.
