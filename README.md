# Daedalus

**Automated loop corrections for stochastic dynamics.** Write a model as stochastic differential
equations, a point process, or a stochastic PDE; Daedalus returns its stationary mean,
correlation functions and higher cumulants, at tree level and with one, two or more loop
corrections, as functions of time lag (and space). It builds the Martin–Siggia–Rose–Janssen–De
Dominicis (MSRJD) action, enumerates the Feynman diagrams and evaluates every diagram's time
integral exactly, with no hand derivation. It is built on [SageMath](https://www.sagemath.org/).

```python
from daedalus.api import compute_cumulants
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE

m = (SDE('quartic OU')
     .parameter('mu', default=1.0).parameter('eps', default=0.02).parameter('D', default=1.0)
     .field('x')
     .drift('x', '-mu*x - eps*x^3')
     .noise('xi', Gaussian(var='2*D'), into={'x': 1}))
res = compute_cumulants(m, k=2, max_ell=1, external_fields=['x', 'x'])
```

`compute_cumulants` and `dd.run` take the `SDE` object itself or its built model dict (`m.build()`).

## Why

Linear-noise and Gaussian approximations describe fluctuations about a fixed point by linearizing
the dynamics. Nonlinearity, non-Gaussian noise (shot noise, jumps, spikes) and their interplay show
up first in the **loop corrections**: shifted means, changed variances and time scales, and nonzero
higher cumulants. Computing them by hand means enumerating diagrams and doing nested time integrals
for each model. Daedalus does both automatically, and the integrals are done in closed form (as
matrix computations on the state-space form of the propagator), so a result is exact for its loop
order and can be pushed to two or three loops where the diagrams allow.

## What it does

- **Models from equations.** `SDE(...).field().drift().noise()` derives the action and the
  mean-field equations from the stochastic equations (Itô, Stratonovich or Marcus); populations with
  indexed parameters, named functions, convolution kernels and general linear operators
  (`(tau*Dt + 1)*v`) are part of the syntax, and equations can be typed as in a paper
  (`dx = -mu*x dt + s dW`). The action can also be written by hand. Chemical reactions and other
  jump processes have their own builder (`dd.JumpProcess`), checked against an exact master equation.
- **Point processes** with any conditional intensity (`.point_process('n', rate)`), including
  intensities that filter their own spike train (nonlinear Hawkes processes), mixed with
  continuous fields, plus a simulator of the same model (`SDE.simulate`).
- **A noise library** of 16 source types, 20 jump laws and named composites (Gaussian, Poisson,
  compound Poisson, gamma, inverse-Gaussian, variance-gamma, NIG, CGMY, Meixner, Skellam, ...),
  each with its cumulant generating function and, for most, an exact sampler.
- **Delays and kernels:** hard delays `x(t - d)` (exact tree, Padé loops with an automatically
  chosen order), distributed delays and any rational kernel, also inside nonlinear terms.
- **Outputs:** cumulants of any order `k`; `C(τ)` at any lag, spectra and kernel integrals in
  closed form; shot-noise δ components reported separately; loop corrections as exact rational
  functions of the parameters (`dd.symbolic_cumulant`); whole covariance matrices with parameter
  derivatives; switch-on transients.
- **Resummation** (opt-in) where the plain loop series diverges: a self-consistent Gaussian
  closure and a screened series.
- **Spatial fields** (stochastic PDEs such as Allen–Cahn and reaction–diffusion) in one to three
  dimensions.
- **A model report** before any heavy computation (`--dry-run`): which checks the model passes,
  an estimate of the loop-expansion parameter, and warnings when a result would be unreliable.

Every example notebook compares the result with an independent simulation.

---

## Quick start

With conda or mamba installed ([Miniforge](https://github.com/conda-forge/miniforge) if you
have neither):

```bash
git clone https://github.com/mszuromi/daedalus.git
cd daedalus
conda env create -f environment.yml     # or:  mamba env create -f environment.yml   (faster)
conda activate daedalus
```

[`environment.yml`](https://github.com/mszuromi/daedalus/blob/main/environment.yml) pulls SageMath 10.9 and the extras from conda-forge —
that is the entire setup. Then, from the repository root, the connected two-point function of
a nonlinear Ornstein–Uhlenbeck process `dx = (-mu x - eps x^3) dt + sqrt(2D) dW`, tree level
plus one loop:

```bash
python - <<'PY'
from daedalus.api import compute_cumulants
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE

m = (SDE('OU quartic')
     .parameter('mu', default=1.0, domain='positive')
     .parameter('eps', default=0.02, domain='positive')
     .parameter('D', default=1.0, domain='positive')
     .field('x')
     .drift('x', '-mu*x - eps*x^3')
     .noise('xi', Gaussian(var='2*D'), into={'x': 1}))
res = compute_cumulants(m, k=2, max_ell=1, external_fields=['x', 'x'], verbose=False)
tree, loop = res['C_tau_by_ell'][0], res['C_tau_by_ell'][1]       # arrays over the lag grid; index 100 is lag 0
print(f"C(0): tree {tree[100].real:.5f}, one-loop {loop[100].real:+.5f}, total {res['C_tau'][100].real:.5f}")
PY
```

It prints `C(0): tree 1.00000, one-loop -0.06000, total 0.94000` in a few seconds: the one-loop
term is the exact first-order correction `-3 eps D^2 / mu^3` to the stationary variance. (Inside
the conda environment `python` is Sage's interpreter; with a native Sage install use
`sage -python` and run from the repository root.)

## Tutorials

The tutorial series in [`notebooks/tutorials/`](https://github.com/mszuromi/daedalus/tree/main/notebooks/tutorials/) builds every model with the
SDE / point-process front end. Each notebook is short, self-contained and ships executed.

| | Tutorial | Covers |
|---|---|---|
| 00 | [Quick start](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/00_quick_start.ipynb) | one SDE end to end: tree, one and two loops, simulation, exact variance |
| 01 | [The SDE front end](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/01_sde_front_end.ipynb) | fields, populations, functions, kernels, paper-style equations, Itô / Stratonovich / Marcus, `show()` and `check()` |
| 02 | [The noise library](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/02_noise_library.ipynb) | every source, jump law and composite in a table; a Lévy-driven OU process vs its exact cumulants and a sampler |
| 03 | [Point processes](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/03_point_processes.ipynb) | linear Hawkes (exact check), nonlinear Hawkes with loops vs `SDE.simulate`, δ components |
| 04 | [Delays](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/04_delays.ipynb) | hard delays (exact tree, Padé loops, automatic order), distributed delays, a delay in a nonlinear term |
| 05 | [Outputs](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/05_outputs.ipynb) | the result dict, `dd.cumulant` (spectra, kernel integrals, modes), `k = 3`, symbolic results, switch-on transients |
| 06 | [Writing the action by hand](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/06_actions_by_hand.ipynb) | `TemporalModelBuilder`, how the SDE builder maps onto it, model files and `dd.run` |
| 07 | [Spatial models](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/07_spatial.ipynb) | a stochastic PDE declared with the SDE front end; pointers to the spatial examples |

[`notebooks/examples/`](https://github.com/mszuromi/daedalus/tree/main/notebooks/examples/) holds worked examples, one per capability, each with a
from-scratch simulation overlay: white, colored and correlated noise, a nonlinear Hawkes process,
delayed feedback, a delayed product nonlinearity, delayed-kernel point processes, a two-compartment
neuron model, and spatial fields.

## The noise library at a glance

A noise source is a process with independent stationary increments, given by its cumulant
generating function per unit time `K(θ)`; it enters the action as `-K(Σ c_x x̃)`. Only infinitely
divisible laws with finite moments are offered. Full table with parameters and cumulant rates:
[tutorial 02](https://github.com/mszuromi/daedalus/blob/main/notebooks/tutorials/02_noise_library.ipynb) and [`docs/noise_library.md`](https://github.com/mszuromi/daedalus/blob/main/docs/noise_library.md).

| Kind | Members (`daedalus.api.noise`) |
|---|---|
| Sources | `Gaussian`, `GaussianVector` (correlated components), `Poisson`, `CompoundPoisson`, `GammaProcess`, `InverseGaussianProcess`, `VarianceGamma`, `NormalInverseGaussian`, `CGMY`, `TemperedStableSubordinator`, `Meixner`, `BilateralGamma`, `Skellam`, `NegativeBinomialProcess`, `Cumulants` (cumulant rates), `CGF` (any expression in `theta`) |
| Jump laws (for `CompoundPoisson`) | `Dirac`, `Exponential`, `Gamma`, `GaussianJump`, `Laplace`, `Uniform`, `Bernoulli`, `Binomial`, `FinitePMF`, `Geometric`, `PoissonJump`, `NegativeBinomial`, `Logarithmic`, `DoubleExponential`, `AsymmetricLaplace`, `Hyperexponential`, `PhaseType`, `ChiSquared`, `LogNormal`, `Weibull` (the last two by their moments) |
| Composites | `a + b` (sum of sources), `merton_jump_diffusion`, `kou_jump_diffusion`, `levy_driven_ou` |

Parameters may depend on fields (state-dependent rates and jump sizes), and `source.sample(dt, n, rng)`
draws exact increments for every source with a sampler (not `Cumulants` or `CGF`).

## Capabilities and limits

| | Supported | Limits |
|---|---|---|
| Expansion | loop expansion about a stable mean-field fixed point; any number of fields and populations | perturbative: needs a small loop parameter (the model report estimates it), or one of the opt-in resummations below; no barrier crossing between wells, no limit cycles |
| Statistics | stationary cumulants of any order `k`; switch-on transients from a mean-field initial state | the practical size is set by the diagram count: e.g. `k = 2` up to three loops for one white-noise field, `k = 4` at two loops, `k = 6` at one loop |
| Noise | Gaussian (white, colored, correlated; Itô, Stratonovich or Marcus), Poisson / point processes, finite-moment Lévy sources, state-dependent parameters | no heavy-tailed (infinite-moment) stable noise; the Stratonovich rule is for Gaussian sources (Marcus covers jumps); two-state (telegraph) noise can be simulated but not expanded |
| Time structure | rational kernels, hard and distributed delays (exact tree, Padé loops) | time-independent dynamics: no explicit `t` in the equations |
| Space | stochastic PDEs in `d = 1..3`: two-point functions (`k = 2`) up to two loops, for one or several fields; higher cumulants of single-field models at chosen points (`spatial_points`) | white Gaussian noise in space and time; conserved noise and Model B dynamics are refused; no growing interfaces (KPZ growth statistics); a result whose quadrature accuracy is not certified carries `status = 'approximate'` |
| Outputs | `C(τ)` on any grid or at any lag, covariance matrices and their parameter derivatives, spectra, kernel integrals, δ components, symbolic rational results | symbolic results for state-space-representable models only (no conductance kernels, size limits) |

## Requirements

The one prerequisite is **SageMath 10.9**. Sage provides Python 3.14 and almost the entire
stack — numpy, scipy, sympy, matplotlib, mpmath, networkx, cysignals, the Jupyter stack
(JupyterLab / notebook / ipykernel / **ipywidgets**), and a `SageMath` Jupyter kernel. Only a
couple of extras are added on top (`numba`, optionally `pydot`).

> Other Sage 10.x releases will likely work, but 10.9 is what the code and the embedded
> notebook kernel (`sagemath-10.9`) are tested against (10.8 was, up to v0.3.1).

## Installation

### Option A — conda environment file (recommended: reproducible, cross-platform)

Works on macOS, Linux, and Windows (via WSL2); needs conda or mamba
([Miniforge](https://github.com/conda-forge/miniforge) if you have neither). From the cloned
repo root:

```bash
conda env create -f environment.yml      # or:  mamba env create -f environment.yml   (faster)
conda activate daedalus
```

[`environment.yml`](https://github.com/mszuromi/daedalus/blob/main/environment.yml) installs SageMath 10.9 plus the `numba`/`pydot`/`graphviz`
extras from conda-forge (validated to resolve on macOS/Linux). For the optional GUI clipboard,
also `pip install pyperclip`.

In the activated environment plain `python` is Sage's interpreter, and the conda-forge `sage`
launcher has no `-python` flag. Wherever this README or CONTRIBUTING says `sage -python`, run
`python` instead (for example `python -m pytest tests/ -q`, `python -m daedalus run config.yaml`).
The conda environment registers a Jupyter kernel named `sagemath`; if a notebook asks for
`sagemath-10.9`, pick it from the kernel menu.

### Option B — native SageMath + extras

1. Install **SageMath 10.9** from the official downloads:
   <https://www.sagemath.org/download.html> (macOS app, Linux binary, or WSL2 on Windows).
   This registers the `sagemath-10.9` Jupyter kernel the notebooks expect.
2. Add the extras into Sage's own Python:

   ```bash
   sage -pip install numba pydot      # pyperclip is optional (GUI copy buttons)
   ```

   `pydot` also needs the system `graphviz` binary for rendering
   (`brew install graphviz` / `apt install graphviz`); it is only used for optional
   diagram plots, with a graceful fallback if absent.

## Install Daedalus

With SageMath set up (Option A or B above), install the package into Sage's Python from PyPI. The
distribution is called `daedalus-msrjd`; the import name is `daedalus`:

```bash
sage -pip install daedalus-msrjd          # in the conda environment of Option A: pip install daedalus-msrjd
```

Then `import daedalus as dd` works from any directory. SageMath itself stays an external prerequisite;
the package adds nothing to the Sage environment beyond itself.

To work on the code, or to run the notebooks, clone the repository and install it editable instead:

```bash
git clone https://github.com/mszuromi/daedalus.git
cd daedalus
sage -pip install -e .
```

The notebooks also run straight from a clone without installing: each opens with a depth-robust cell
that puts the repository root on the Python path.

## Package layout

Everything lives in one package, `daedalus`:

| path | what it is |
|---|---|
| [`daedalus/__init__.py`](https://github.com/mszuromi/daedalus/blob/main/daedalus/__init__.py) | the `dd` front-end — `import daedalus as dd`; the entry point for notebooks **and** scripts |
| [`daedalus/api/`](https://github.com/mszuromi/daedalus/tree/main/daedalus/api/) | the user-facing layer `dd` wraps (`compute_cumulants`, `ModelBuilder`, `generate_report`, `save_npz`) |
| [`daedalus/engine/`](https://github.com/mszuromi/daedalus/tree/main/daedalus/engine/) | the core engine: symbolic field theory → diagram enumeration → loop integration |
| [`daedalus/simulations/`](https://github.com/mszuromi/daedalus/tree/main/daedalus/simulations/) | independent numerical simulators used to validate the analytic results |
| [`daedalus/models/`](https://github.com/mszuromi/daedalus/tree/main/daedalus/models/) | the shipped `*.model.py` specs loaded by `dd.load_model(name)` |

`dd.load_model(name)` also finds your own `<name>.model.py` files in the directories listed in
`DAEDALUS_MODELS_PATH` (separated like `PATH`) and, in a clone, in a top-level `models/` folder; a path
to a `*.model.py` file works too. The former top-level packages `api`, `engine` and `simulations` are
now `daedalus.api`, `daedalus.engine` and `daedalus.simulations`. For one release the old names still
import (with a `DeprecationWarning`) and give the same modules.

## Using it from a script

`dd` runs from a plain `sage -python` script, not just notebooks:

```python
import daedalus as dd
model, mod = dd.load_model('allen_cahn_1d_subcritical_infinite')
res = dd.run(model, dd.Config(k=2, max_ell=1, chi_grid=(-6, 6, 49)), mod)
```

For lower-level access the API layer is importable directly, e.g. `from daedalus.api import compute_cumulants`.

External fields (`external_fields`, the `k` legs) are written with the plain field names: `['x', 'x']` for a field
with one unit, `[('v', 1), ('v', 2)]` for two units of a population (`'dx'`, the fluctuation name, is an accepted
alias; the results are identical). At `k = 1` the result is the loop shift of the mean, `<x> - x*`, which is 0 at
tree level: the mean is `res['mf_values']['xstar']` plus the sum of the shifts, and `dd.Config(output='moment')`
gives the loop-corrected mean directly (`res['moment']`). In `noise(..., into={'x': c})` the value `c` is the
coupling coefficient of the noise in the equation of `x` (`dx = ... + c dW`), not a population index.

Models can also be declared line by line, without writing the action (`daedalus/api/sde.py`): each line
contributes its own action term (`.drift` / `.equation`, `.noise`, `.point_process`). A spike-only
exponential Hawkes network whose rates filter the spike trains themselves (one kernel per
connection, `r[i,j]`), with a simulation of the same model:

```python
import numpy as np
from daedalus.api.sde import SDE
from daedalus.api.delay import Kernel
from daedalus.api import compute_cumulants
from daedalus.api.pp_simulate import cross_covariance
m = (SDE('Hawkes').population('E', size=2)
     .parameter('a', default=[1.0, 1.0], indexed_by=['E'])
     .parameter('Em', default=[-1.5, -1.5], indexed_by=['E'])
     .parameter('tau', default=[[2.0, 2.0], [2.0, 2.0]], indexed_by=['E', 'E'], domain='positive')
     .parameter('w', default=[[0.4, 0.4], [0.4, 0.4]], indexed_by=['E', 'E'])
     .define_kernel('r', kernel=Kernel.exponential('tau[i,j]'), indexed_by=['E', 'E'])
     .point_process('n', 'a*exp(Em + sum(w[i,j]*Conv(r[i,j], n[j]) for j in E))', population='E'))
lags = np.array([2, 4, 8])                                     # in bins of 0.25
res = compute_cumulants(m.build(), k=2, max_ell=1, external_fields=[('n', 1), ('n', 2)],
                        tau_grid=lags * 0.25, parallel=False, verbose=False)
C = np.real(res['C_tau_by_ell'][0] + res['C_tau_by_ell'][1])  # tree + one loop
rec = m.simulate(T=500, dt=0.01, n_paths=200, bin=0.25, seed=1)  # a simulator of the same model
cov, se = cross_covariance(rec, ('n', 0), ('n', 1), lags)
print(res['status'], ' tau:', lags * 0.25)
print('theory    ', np.round(C, 4))
print('simulation', np.round(cov, 4), '+-', np.round(se, 4))
```

prints (about a minute, most of it the simulation)

```
ok  tau: [0.5 1.  2. ]
theory     [0.0172 0.0141 0.0095]
simulation [0.0207 0.0128 0.0089] +- [0.0021 0.0014 0.0018]
```

Check `res['status']` after a run: `'ok'` is complete; `'incomplete'` means some diagrams could not be
evaluated and the result is missing those terms; a spatial result whose quadrature accuracy is not
certified is `'approximate'`; a delayed model whose Padé error estimate misses its tolerance is
`'target_missed'` (each case also warns).

Equations name their operators (`daedalus/api/operators.py`). The time derivative is `Dt` by default, so the models above
need no declaration (`∂t` in an equation is the same operator); `.operator('D_t', TimeDerivative())` renames it.
An operator is written in product style (`(tau*Dt + 1)*v`, `D*lap*u`) or call style (`Dt(v)`, `lap(u)`). An operator
name may not collide with a field, parameter or function, nor with an increment of the paper-style syntax below
(`dt`, `dW`, `dN`). A `Laplacian()` together with `SDE(name, space=d)` makes the model an SPDE in `d` dimensions,
with space-time white noise `Gaussian(var=..., space='white')`. It builds the same model as a hand-written
`SpatialModelBuilder` action. One-loop stochastic Allen-Cahn, $\partial_t\phi = D\nabla^2\phi - \mu\phi - \lambda\phi^3 + \eta$:

```python
from daedalus.api.sde import SDE
from daedalus.api.operators import Laplacian
from daedalus.api.noise import Gaussian
from daedalus.api import compute_cumulants
m = (SDE('Allen-Cahn', space=1)                      # space=d: an SPDE in d dimensions
     .operator('lap', Laplacian())
     .parameter('mu', default=1.0, domain='positive').parameter('D', default=1.0, domain='positive')
     .parameter('lam', default=0.1, domain='positive').parameter('T', default=1.0, domain='positive')
     .field('phi')
     .equation('phi', lhs='Dt(phi)', rhs='D*lap(phi) - mu*phi - lam*phi^3')
     .noise('eta', Gaussian(var='2*T', space='white'), into={'phi': 1}))
res = compute_cumulants(m.build(), k=2, max_ell=1, external_fields=[('phi', 1), ('phi', 2)],
                        tau_max=1.0, tau_step=0.5, spatial_grid=(0.0, 4.0, 9))
```

A Laplacian of an expression (`g*lap(phi^2)`, a conserved derivative vertex) is supported, through the spatial
operator IR. Temporal-only features with a Laplacian are refused, not dropped: populations, kernels and delays, point
processes, non-Gaussian noise, and the Stratonovich and Marcus rules. Conserved noise (`Gaussian(var, space='conserved')`, the
divergence of a white vector noise) is refused in every form it can be written: the spatial integrator carries one
constant noise vertex per correlation line, and Model B dynamics also need the `k^4` propagator of `lap(lap(u))` and
the `lap(u^3)` vertex, which it refuses too.

Before computing anything, an `SDE` can show what it derived. `m.check()` prints and returns a report (a dict) with the
declarations, the derived action split by origin (one term per field and per noise source), the mean-field equations,
the interpretation corrections (the Stratonovich or Marcus terms, each labelled with its source), the vertex table (the
numbers of response and field legs, the coefficient at the saddle, the degree and the loop orders a vertex can enter),
the propagator structure, and warnings (a truncated Marcus series, terms that enter the mean field only, the
analyzer's findings). It integrates nothing; it costs the expansion of the action, about a second for a small model.
`m.latex()` returns LaTeX strings (`'sde'`, `'noise'`, `'action'`, `'mean_field'`) and compiles nothing. A malformed
expression is refused when it is declared, with a caret under the failing character, the field or noise it belongs
to, and a hint:

```python
from daedalus.api.sde import SDE
from daedalus.api.noise import Gaussian
m = (SDE('OU quartic').parameter('mu', default=1.0, domain='positive')
     .parameter('eps', default=0.02, domain='positive').parameter('D', default=1.0, domain='positive')
     .field('x').drift('x', '-mu*x - eps*x^3').noise('xi', Gaussian(var='2*D'), into={'x': 1}))
report = m.check()                  # prints the report below; report['vertices']['rows'] is the vertex table
tex = m.latex()                     # tex['sde'] is dx = (-eps x^3 - mu x) dt + sqrt(2 D) dW_xi, as LaTeX
```

```text
Vertices (Taylor order 4; loops listed for k=2, max_ell=1)
  resp  field  degree  kind              loops  monomial -> coefficient
     1      2       3  interaction           1  xt1*dx1^2 -> 3*eps*xstar1
     1      3       4  interaction           1  xt1*dx1^3 -> eps
```

```text
equation('x') rhs: undeclared symbol 'epsilon'
    -mu*x - epsilon*x^3
            ^
    hint: did you mean 'eps'? (otherwise declare 'epsilon')
```

Equations can also be written as in a paper, one per line (`m.sde(...)`, `daedalus/api/sde_paper.py`). Each term ends in
`dt` (the drift), `dW` (a standard Wiener process), `dN(rate)` (a Poisson process) or `d<X>_<name>` for a source passed
in `noises=`; the factor in front is the coupling, and a subscript names a process shared by several equations. A
circle before the differential (`∘ dW`, ASCII `o dW`) makes that term Stratonovich (Gaussian) or Marcus (jump); a plain
term is Ito, so one model can mix them. Each line becomes the usual declarations (`.field`, `.drift` / `.equation`,
`.noise(..., into=, interpretation=)`), so the model is byte-identical to the one those calls build.
Every declaration also returns its Sage symbol, so expressions may be Sage objects as well as strings
(`x = m.field('x')`, `mu = m.parameter('mu', ...)`, then `m.drift(x, -mu*x)`); the chained style still works, and a
noise source is exposed as a field with `as_field=` (`couples=` and `expose=` are the former names of `into=` and
`as_field=`). A line may also put a linear operator on the left, with the right side per unit time and noise as
`c dW/dt`: `(tau*Dt + 1)*v = E + sum(w[i,j]*v[j] for j in pop) + s dW/dt`. A second- or higher-order left side, such as
`(m*Dt^2 + gamma*Dt + k)*x` (in a line or in `.equation`), is embedded as a first-order system with the velocity
`xdot` declared for you, and a pure integrator (`dx = v dt`, `.drift('x', 'v')`) takes its mean field from the whole
system. Coloured noise is `Gaussian(var, kernel=Kernel.exponential('tau'))` (with `from daedalus.api.delay import Kernel`; any
rational `Kernel`), embedded as extra fields, and `GaussianVector(cov=[[1, 'rho'], ['rho', 2]])` with `into={'x': [1, 0], 'y': [0, 1]}` is
correlated white noise:

```python
from daedalus.api.sde import SDE
m = (SDE('Mixed noise').parameter('mu', default=1.0, domain='positive')
     .parameter('s', default=0.5, domain='positive').parameter('g', default=0.3, domain='positive')
     .sde('dx = (-mu*x) dt + s dW_a + g*x ∘ dW_b'))          # dW_a is Ito, dW_b Stratonovich
fix = m.check(verbose=False)['corrections']                 # only W_b gets the drift g^2 x / 2
text = m.sde_text()                                         # the equations back as text; m.sde(text) rebuilds m
```

A delayed field is written `x(t - d)` (or `v[j](t - d)` inside a population sum, or in a point-process rate) and
becomes the hard-delay kernel. `m.connectivity('w', W)` declares a weight matrix from a numpy array (`w[i,j]` onto unit
`i` from unit `j`; `between=(post, pre)` for two populations). `m.observable('rate', 'phi(v)')` names a function of
the fields that `compute_cumulants` takes as an external leg (`('rate', u)` for one unit of a population): exact at
every order when it is linear in the fields; for a nonlinear one, the mean to one loop and the k = 2 tree (higher
orders are refused). `m.to_text()` writes the model as the YAML `sde:` block of a config, and `SDE.from_text(text)`
(or `daedalus run`) reads it back into the same model:

```python
import numpy as np
from daedalus.api import compute_cumulants
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE
m = (SDE('Delayed network').population('E', size=2)
     .connectivity('w', np.array([[0.0, 0.4], [0.3, 0.0]]))            # w[i,j]: onto unit i from unit j
     .parameter('d', default=0.5, domain='positive').parameter('D', default=0.05, domain='positive')
     .field('v', population='E')
     .equation('v', '(Dt + 1)*v', 'sum(w[i,j]*v[j](t - d) for j in E)')  # v[j](t - d): a delayed field
     .noise('xi', Gaussian(var='2*D'), into={'v': 1})
     .observable('power', 'v^2'))
r = compute_cumulants(m, k=1, max_ell=1, external_fields=[('power', 1)], tau_grid=[0.0], verbose=False)
power = r['observable']['mean']        # <v_1^2> = f(v*) + the one-loop shift (here the exact variance)
text = m.to_text()                     # the YAML sde: block; SDE.from_text(text) rebuilds m
```

### Gaussian-jittered exogenous inputs

The exact time integrator needs rational, causal kernels, so a Gaussian density is refused as a kernel. On an
EXOGENOUS input (a point process, or an exposed noise source, whose rate holds no field), `Kernel.gaussian(sigma,
tol=1e-6)` (`daedalus/api/delay.py`, `daedalus/api/_gaussian_fit.py`) is allowed: shifting a stationary input in time changes no
stationary statistic of the network it drives, so the density is shifted by `T` (5.25 sigma at `tol = 1e-6`), fitted
by a rational kernel with L1 error at most `tol` (16 states at `1e-6`, 27 at `1e-9`), and the shift is dropped. The mean
is exact. `result['input_jitter']` and the ledger entry `jitter:<input>` report the fit and a relative error bound per
cumulant order (`2`: the spectral error of the fit, which second-order statistics see only through
`|g(omega)|^2`; `k >= 3`: `(1 + l1)^k - 1`). Refused, by name: a source whose rate depends on a field (feedback
breaks the shift), a jitter on a field that is not such a source, a use of the input without the jitter or with
another jitter, the input itself as an external leg (its cross-cumulants would move by `T`), and switch-on runs:

```python
from daedalus.api.sde import SDE
from daedalus.api.delay import Kernel
from daedalus.api import compute_cumulants
m = (SDE('Jittered input')
     .parameter('tau', default=1.0, domain='positive').parameter('tauX', default=0.5, domain='positive')
     .parameter('lam', default=2.0, domain='positive').parameter('p', default=0.7)
     .parameter('w', default=1.3).parameter('sigma', default=0.3, domain='positive')
     .define_kernel('kX', kernel=Kernel.exponential('tauX'))
     .define_kernel('g', kernel=Kernel.gaussian('sigma', tol=1e-6))     # acausal: exogenous inputs only
     .point_process('n', 'lam', jump_size='p')                             # the Poisson mother events
     .field('v').equation('v', lhs='(tau*Dt + 1)*v', rhs='w*Conv(kX*g, n)'))
res = compute_cumulants(m.build(), k=2, max_ell=0, external_fields=[('v', 1), ('v', 1)])
bounds = res['input_jitter']['n']['fit']['bound_by_order']             # {1: 0.0, 2: 3.9e-07, 3: 2.2e-06, ...}
```

Here the input drives a single unit. In a population model, an unindexed input `nX` used in a population's equation or
rate follows the bare-name broadcast rule: each unit gets its own INDEPENDENT copy (`mf_values['nXstar']` has one
entry per unit). An input SHARED by all units needs a population of size 1, `.population('X', size=1)` with
`.point_process('nX', 'lamX', population='X')` and `sum(u[i]*Conv(kX*g, nX[j]) for j in X)` in the rate.

### Spectra and integrated correlators (k = 2)

`spectra=` asks for exact spectral and integrated outputs, computed from the state-space triples of the run with no
lag grid and no quadrature (`daedalus/api/spectra.py`). They are given per loop order and in total:

```python
import numpy as np
import daedalus as dd
from daedalus.api import compute_cumulants
model = dd.load_model('ou_quartic')[0]
res = compute_cumulants(model, k=2, max_ell=1, external_fields=['x', 'x'],
                        tau_grid=np.array([0.0]),             # the equal-time point is enough
                        spectra={'omega': (0.0, 10.0, 201), 'T': [1.0, 10.0]})
sp = res['spectra']       # also dd.Config(spectra=...), dd.spectra(res, omega, T), YAML question.spectra
sp['S'], sp['S_by_ell']   # S(omega) on the grid
sp['S0']                  # S(0)
sp['integral']            # int_0^T C for each T (integral_neg: int_{-T}^0)
sp['integral_inf']        # int_0^inf C
sp['tau_c']               # int_0^inf C / C(0)
```

- **Conventions.** `C(tau) = kappa(x_1(t), x_2(t + tau))`, as `C_tau`. The spectrum is
  `S(omega) = int C(tau) exp(+i omega tau) dtau`, with no `1/2pi`; for a cross pair it is `<x1^(omega) x2^(omega)*>`,
  and `S_21 = conj(S_12)`. `Cumulant.spectrum` uses the opposite sign of the exponent.
- **Shot-noise spikes.** The spike `w delta(tau)` at `tau = 0` is in `S` (as a flat floor `w`) and in `delta0`, and in
  neither window, so `S(0) = integral_inf + integral_inf_neg + delta0`.
- **Equal times.** `C0` is the Ito left limit `C(0-)`.
- **Truncated correlation time.** `tau_c_by_ell[l]` is the correlation time of the cumulant truncated at order `l`.
- **Fallback.** Loop orders without triples (pole engine, pole-cluster deformation) use adaptive quadrature, report
  error estimates and give an `MEFallbackWarning`; `method='exact'` refuses them instead.
- **Refused.** Spatial models, switch-on runs and `discard=True` are refused.

### Exact master-equation oracle for jump models

`dd.master_equation(transitions, ...)` (`daedalus/api/master_equation.py`) solves a lattice jump process exactly: the stationary
law, the cumulants `kappa_1..kappa_4` and the lag correlations `C(tau)` (sparse LU and Krylov `e^{tau Q}`), each with a
residual, a truncation flux and a Krylov error. It extrapolates to the diffusion limit and, for string rates, builds the
matching SDE-front-end model and tabulates `compute_cumulants` against the exact values (`compare_with_daedalus`).

```python
import daedalus as dd
me = dd.master_equation([('lam', +1), ('mu*x', -1)], params=dict(lam=20.0, mu=1.0), box=(0, 100))
k4 = me.cumulants(4)[4]                  # kappa_4 = lam/mu
cc = me.correlation([0.0, 1.0, 2.0]).C   # (lam/mu) exp(-mu tau)
```

See `docs/master_equation.md` for the conventions, the diagnostics and what the loop expansion should and should not
match.

### Reaction / transition builder for jump processes

`dd.JumpProcess` (`daedalus/api/jump_process.py`) maps chemical-kinetics and shot-noise models straight to the jump-noise action.
Declare species, parameters, a system size `Omega` and either mass-action reactions (`'A + B -> C'`, `'2A -> B'`,
`'-> A'`, `'A <-> B'`, with a choice of combinatorial convention) or general `transition(rate, jump)` channels. It builds
the SDE-front-end model (zero drift and one state-dependent `Poisson` source of size `1/Omega` per transition, the jump
vector as couplings; the action text is that of the hand-written model), and hands the same transitions to the exact
master equation: `to_master_equation()`, and `compare()` for a table of the loop-order cumulants against it.

```python
import daedalus as dd
jp = (dd.JumpProcess('dimerisation').species('A', 'B')
      .parameter('s', 2.0).parameter('k1', 1.0).parameter('k2', 0.5).system_size(50)
      .reaction('-> A', rate='s').reaction('2A -> B', rate='k1').reaction('B ->', rate='k2'))
cmp = jp.compare(ks=(1, 2), max_ell=1)             # loop orders vs the exact master equation
rel_err = {r['cumulant']: r['rel_error'][1] for r in cmp.rows}      # one loop: O(1/Omega^2)
```

See `docs/jump_process.md` for the conventions and refusals.

### Covariance matrix over many fields, and parameter derivatives (k = 2)

`dd.covariance_matrix` returns `Sigma[n, i, j] = <dx_i(0) dx_j(tau_n)>` for every pair of a list of fields in one call
(`daedalus/api/covariance.py`). The mean field, propagator and poles are computed once for the whole matrix, and each pair's
diagrams are enumerated and evaluated once. Every computed entry is the separate `compute_cumulants` result on the
same grid, bit for bit:

```python
import numpy as np
import daedalus as dd
model = dd.load_model('ou_quartic_coupled')[0]
cm = dd.covariance_matrix(model, ['x', 'y'], 1, tau_grid=np.array([-2.0, 0.0, 2.0]),
                          derivatives=['J1'])     # also dd.Config(covariance={...})
cm['Sigma']                    # (n_tau, 2, 2), complex like C_tau; per loop order: cm['Sigma_by_ell']
cm['Sigma0']                   # the tau = 0 matrix
d = cm['derivatives']['J1']
d['dSigma'], d['error']        # dSigma/dJ1 and its error estimate
d['dmf']                       # dx*/dJ1 of the saddle (implicit differentiation)
```

- **Lower triangle.** The pairs `i <= j` are run. The `(j, i)` entry is `C_ij(-tau)` where `-tau` is on the grid and
  `tau != 0`. The other points get their own `(j, i)` run: `tau = 0` is the Ito left limit `C_ji(0-)`, which differs
  from `C_ij(0)` when `C_ij` jumps at 0, as a spike train's cross-covariance can. `pairs='all'` runs every ordered pair.
- **Derivatives.** They are fourth-order central differences (steps `h` and `2h`, `h = 1e-3 |theta|`) of the shared
  pass, with four extra passes per parameter. `error` is a conservative estimate. A stencil whose saddles leave the
  base point's branch is refused with `CovarianceDerivativeError`.
- **Options.** The other `compute_cumulants` options are passed to every run, and each run keeps its own memory
  guard. Spatial models, `t_min` and `spectra` are refused.

### Resummation at strong coupling (opt-in, k = 2)

The loop series is asymptotic: for OU quartic it is already 15-20 % off at `g = eps D / mu^2 = 0.1` and diverges
beyond. Two opt-in resummations stay accurate there (`daedalus/api/hartree.py`, `daedalus/api/resum.py`). Without `resum=` nothing
changes.

```python
import numpy as np
import daedalus as dd
model, mod = dd.load_model('ou_quartic')
p = {'mu': 1.0, 'eps': 1.0, 'D': 1.0}         # g = 1: the plain two-loop variance is 46x too large
h = dd.hartree(model, p)                       # the self-consistent Gaussian (all cactus diagrams)
h.cov, h.rates, h.C([0.0, 0.5])                # Sigma, decay rates, C(tau) = Sigma exp(A^T tau)
cfg = dd.Config(k=2, max_ell=2, resum='screened', parameters=p, tau_grid=np.array([0.0, 0.5]))
r = dd.run(model, cfg, mod)
r['C_tau'], r['C_tau_by_order']                # screened order N = max_ell, and orders 0..N
r['resummation']['kappa'], r['resummation']['spread_last_two']
```

- **Hartree** (`dd.hartree`, `Config(resum='hartree')`). It solves `<f> = 0`, `A Sigma + Sigma A^T + <Q> = 0`,
  `A = <df/dx>` in the Gaussian itself: the Gaussian moment closure. For OU quartic the equal-time error is at most
  14 % at any coupling. It has no `kappa_3`/`kappa_4`, a single exponential in `tau` and no hopping between wells.
  Several stable solutions give a `HartreeBistabilityWarning`. It also returns `.spectra()` (the `dd.spectra` keys) and
  `Config(covariance=True)` gives the covariance-matrix layout.
- **Screened series** (`Config(resum='screened')`). The existing loop orders are re-expanded around a trial
  propagator on the line from the tree (`kappa = 0`) through Hartree (`kappa = 1`). `kappa` is fixed by minimal
  sensitivity, and an even order takes the odd order's mass. At three loops the OU quartic equal-time error is 8.6e-4
  at `g = 1` and 4.5e-3 at `g = 1000`. `C_tau_spread` (`C_N - C_{N-1}`) is the error estimate, and
  `C_tau_loops_by_ell` keeps the plain series.
- **Scope.** Temporal, white or Markov-embedded noise, no kernels, delays or derivative vertices. Spectra and
  `covariance=` are supported. See `docs/resummation.md`.

## Running from a config file

The `daedalus run` command takes a YAML file instead of a script (needs PyYAML, which the conda environment has):

```bash
sage -python -m daedalus run config.yaml --dry-run   # validate, print the resolved config and the analyzer report, compute nothing
sage -python -m daedalus run config.yaml             # compute and write the outputs
daedalus run config.yaml                             # the same, once installed (console script `daedalus`)
```

Run these from anywhere once the package is installed (see *Install Daedalus*), or from the root of a clone; otherwise Python cannot find the `daedalus` module.

```yaml
# config.yaml: the connected 2-point function of the OU quartic model, tree + 1 loop
model: ou_quartic                  # a model name (dd.list_models()), or a path to a *.model.py
parameters:                        # numbers, or lists of numbers for indexed parameters
  mu: 1.0
  eps: 0.02
question:
  k: 2
  max_ell: 1
  external_fields: [x, x]                    # k field names, or [field, unit] pairs
  tau_grid: {start: -6, stop: 6, num: 25}    # or an explicit increasing list
  taylor_order: 4                            # optional; default is chosen from k and max_ell
policy:
  use_cache: true
  parallel: false
  verbose: false
outputs:                           # relative paths are relative to this file
  npz: results/ou.npz
  csv: results/ou.csv
  plot: results/ou.png
  # report_pdf: results/ou.pdf     # temporal models only
```

Every section but `model` is optional; an omitted `k`, `max_ell`, `external_fields` or `tau_grid` takes
the model's own default, exactly as `dd.run` does. `points` (spatial models with k >= 3) is the
`(n_points, k-1, 2)` list of `(x_j, tau_j)` events. Unknown keys and bad values stop the run with the
line number, e.g. `config.yaml: line 7: unknown key 'taylor' in 'question'`. A run also writes
`config_resolved.yaml` (every default filled in; itself a valid config) and `run_info.json` (package
version, git commit, resolved options, wall time) next to the first output.

More keys. `question.chi_grid` (alias `spatial_grid`) is the spatial-difference grid of a spatial model,
written like `tau_grid`: a `{start, stop, num}` mapping is a range, a list is literal points, and a
3-element list that looks like a range (`[-5, 5, 51]`) is an error, as in `dd.Config`. `output: results/`
(a directory) or `output: results/ou1` (a file stem) writes `.npz`, `.csv` and `.png` there, with
`config_resolved.yaml` and `run_info.json` beside them (prefixed with the stem when it is one); an explicit
`outputs:` entry wins for its kind. A list-valued parameter must have the shape the model declares (the sizes of
its populations), otherwise the run stops with the line number.

An inline SDE can replace `model:` (built with `daedalus.api.sde.SDE`, which derives the action and the mean-field
equations; the noise `type` is a class of `daedalus.api.noise`, the other keys are its arguments):

```yaml
sde:
  name: OU quartic
  parameters: {mu: {default: 1.0, domain: positive}, eps: 0.02, D: {default: 1.0, domain: positive}}
  fields: [x]
  drift: {x: "-mu*x - eps*x^3"}
  noise:
    xi: {type: Gaussian, var: "2*D", couples: {x: 1}}
  stability_analysis: true
```

The block also takes `n_populations`, `space`, `operators`, `populations`, `functions`, `kernels` (a
`Kernel.gaussian` jitter as `{gaussian: {sigma: s, tol: 1e-6}}`),
`point_processes`, field entries with attributes (`- v: {population: E}`), `equations` with `velocity`, noise
`as_field` / `population` / `kernel` (a Gaussian's filter image), `extra_action`, `boundary`, `dyson` and
`observables`. `SDE.to_text()` writes a Python-built model in this form (checked to read back into the same model),
and `SDE.from_text()` reads it.

`--dry-run` also prints the model analyzer's report table for the question (gates G0-G5: structure, mean
field, poles, noise class, the loop-parameter estimate `g_eff` and the Taylor check; no diagram
enumeration, no integrals) as YAML comments, so the output is still a valid config. The same table is
`daedalus.api.analyze.analyze(model).table()` (or `result['analysis'].table()` after a run) and `dd.run` prints it when
`verbose=True`:

```text
Model report: OU Quartic (white noise)                                    [OK; 0 warning(s), 0 info]
----------------------------------------------------------------------------------------------------
question   k=2  max_ell=1  external=[('x', 1), ('x', 1)]
route      phase_j_per_diagram (predicted)
model      temporal; 1 physical / 1 response component(s); 4 parameter(s); Taylor order 4;
           time-homogeneous yes
vertices   polynomial yes; species [(1, 2), (1, 3)]; max degree 4; state-dependent noise no
noise      white; Gaussian yes; cross-correlated no
saddle     1 found, 1 stable; selected #0 stable yes; marginal modes 0
poles      n=1; rate min/max 1 / 1; fast/slow 1; repeated no; close pairs 0; delta part no
regime     g_eff 0.06 (small, warn > 0.2)
cost       analysis 12.3 ms
----------------------------------------------------------------------------------------------------
findings   none
```

## Verify the install

From the repository root:

```bash
sage -python - <<'PY'
import sys; sys.path[:0] = ['.', 'notebooks']
import daedalus as dd
model, mod = dd.load_model('ou_quartic')
res = dd.run(model, dd.Config(k=2, max_ell=0), mod)
print('OK —', dd.summary(res).splitlines()[0])
PY
```

Expected output: `OK — model : 'OU Quartic (white noise)'`.

## Choosing the Phase J engine

The time integrals of the loop diagrams are evaluated, by default, as matrix computations on the
state-space form of the propagator (no poles or residues), which keeps its accuracy where the
decay rates of a model are equal or close. A case that route cannot take (a noise-kernel box, a
spatial model) uses the pole engine automatically, and the result records which engine served
each part (`result['phase_j_engine']`). To use the pole engine everywhere, set
`DAEDALUS_PHASE_J_ENGINE=poles` before the run (for example `DAEDALUS_PHASE_J_ENGINE=poles python
script.py`); this gives the numbers of the release before the change. Phase J refuses to exhaust
memory: `PHASE_J_MEM_BUDGET_GB` sets the cap in GB (`off` for no limit; zero or a negative value is
refused). Unset, the cap is 6 GB or a quarter of the machine's memory, whichever is larger, and never more
than 60 % of the memory minus what the process already holds (with a floor of 0.5 GB or 10 % of the memory).
A run over it stops with `PhaseJResourceError` and the numbers to raise it. See [`ARCHITECTURE.md`](https://github.com/mszuromi/daedalus/blob/main/ARCHITECTURE.md).

## Prediagram cache

The package ships the diagram skeletons for 21 `(k, ell)` cells (up to `k = 6, ell = 1` and `k = 2, ell = 4`); the first use of a cell rebuilds its records from the stored classes, under a second for the small ones and growing with the class count. For any other cell, `dd.build_cache(cells, dest=None, dry_run=False)` first prints what exists (shipped / local / missing), the class count (known or extrapolated), and the estimated build time and memory, and then builds the missing cells into `dest` (default `saved_prediagrams`). `dry_run=True` stops after the report and writes nothing. Note that using a cell later needs about 11 kB of memory per class.

```python
import daedalus as dd
dd.build_cache([(3, 4), (4, 3)], dry_run=True)   # what would it cost?
```

Two large cells, `(4, 3)` (7.3 million classes, 15 MB compressed) and `(6, 2)` (12.5 million classes,
29 MB), are too big for git and are published as release assets. Nothing is downloaded unless you ask:
`dd.fetch_cache(cells='all')` (or `cells=[(4, 3)]`, `cells=[(6, 2)]`) downloads the cells into `saved_prediagrams/` and
checks size, SHA-256, format stamp and class count against
[`daedalus/engine/enumeration/fetch_manifest.json`](https://github.com/mszuromi/daedalus/blob/main/daedalus/engine/enumeration/fetch_manifest.json) before it accepts a file.
Using such a cell later needs about 11 kB of memory per class (about 80 GB for `(4, 3)`), so fetching is
mostly for machines that can hold it.

## Run the notebooks

```bash
sage -n jupyter          # native Sage install
# or, inside the conda environment:
jupyter lab
```

Then open one of:

| notebook | purpose |
|---|---|
| [`notebooks/tutorials/`](https://github.com/mszuromi/daedalus/tree/main/notebooks/tutorials/) | the tutorial series (start with `00_quick_start.ipynb`) |
| [`notebooks/model_builder.ipynb`](https://github.com/mszuromi/daedalus/blob/main/notebooks/model_builder.ipynb) | point-and-click model builder (the `ModelUI` form) |
| [`notebooks/model_runner.ipynb`](https://github.com/mszuromi/daedalus/blob/main/notebooks/model_runner.ipynb) | load and run any saved `daedalus/models/*.model.py` |
| [`notebooks/examples/`](https://github.com/mszuromi/daedalus/tree/main/notebooks/examples/) | one notebook per capability, each with a simulation overlay |
| [`notebooks/legacy/`](https://github.com/mszuromi/daedalus/tree/main/notebooks/legacy/) | the earlier guided tour of the hand-written model builder |

If a notebook reports its kernel (`sagemath-10.9`) is missing — e.g. your Sage registered a
differently-named kernel — just pick your **SageMath** kernel from Jupyter's kernel menu.

## Dependencies (tested versions)

| component | tested version | source | needed for |
|---|---|---|---|
| **SageMath** | **10.9** | *install this* | the whole framework |
| Python | 3.14 | Sage | — |
| numpy / scipy / sympy / mpmath | 2.4.4 / 1.17.1 / 1.14.0 / 1.4.1 | Sage | core computation |
| matplotlib | 3.10.8 | Sage | plotting |
| networkx | 3.6.1 | Sage | diagram / report bookkeeping |
| cysignals | 1.12.6 | Sage | interruptible long computations |
| JupyterLab / notebook / ipykernel | 4.6 / 7.6 / 7.3 | Sage | running the notebooks |
| ipywidgets | 8.1.8 | Sage | the graphical model builder (`ModelUI`) |
| **numba** (+ llvmlite) | 0.68.0 (+ 0.50.0) | **extra** (`sage -pip` / conda) | loop-integrator speed; **required** by the numba simulation cells in `examples/` (the pipeline itself falls back to pure Python without it) |
| pydot | 4.0.1 | extra (optional) | optional diagram / prediagram plots (needs the `graphviz` binary) |
| pyperclip | — | extra (optional) | optional copy buttons in the GUI |

Everything marked *Sage* comes with a standard SageMath 10.9 install; only the **extra** rows
are installed separately (Option A folds them into `environment.yml`; Option B uses
`sage -pip install`).

## Tests (optional)

```bash
sage -python -m pytest tests/ -q
```

## Changes between versions

See [`CHANGELOG.md`](https://github.com/mszuromi/daedalus/blob/main/CHANGELOG.md). Version 0.2.0 changes the numbers of some models with
instantaneous (δ) propagator parts, and integrates every Phase J region exactly, without an
integration box, which moves models with slow modes (for example the one-loop of
`single_population_quad_exp_test` by up to 6 %). The pre-0.2.0 rollback switches
(`DAEDALUS_PHASE_J_LEGACY`, `DAEDALUS_PHASE_J_DD_KERNELS`, ...) are retired: setting one warns once and is
ignored, so the pre-0.2.0 numbers are not reproducible in-process. Files saved with
`dd.save_npz` record the version that wrote them, and `dd.load_npz` warns when a file predates
the change.

## Citing

If you use Daedalus in your research, please cite the software ([`CITATION.cff`](https://github.com/mszuromi/daedalus/blob/main/CITATION.cff);
GitHub's "Cite this repository" button gives the same in other formats):

```bibtex
@software{daedalus,
  author  = {Szuromi, Matthew and Ocker, Gabriel K.},
  title   = {Daedalus: automated loop corrections for stochastic dynamics (MSRJD field theory framework)},
  url     = {https://github.com/mszuromi/daedalus},
  note    = {version as in CITATION.cff},
  year    = {2026}
}
```

## License

BSD 3-Clause; see [`LICENSE`](https://github.com/mszuromi/daedalus/blob/main/LICENSE).
