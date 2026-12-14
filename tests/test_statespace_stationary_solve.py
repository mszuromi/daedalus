"""
tests/test_statespace_stationary_solve.py
=========================================
The state-space route's stationary resolvent solves
(``daedalus/engine/integration/time_domain/statespace.py``):

* the structured per-axis back substitution of ``(⊕ a_e) y = -r``
  (``_SolveData``: per-edge triangular bases, back substitution over the
  leading axes, a LAPACK ``?trsyl`` leaf) against a dense solve of the
  Kronecker sum, for every split ``_split_plan`` can choose, triangular /
  reversed / Schur entries, scalar axes, real and complex models, and the
  shifted solves of the C0 output;
* the factorised stationary states of downsets that split into parts joined
  by no edge (``SubsetSS.stationary``) against the solved ones, with the
  parts' active edges interleaved in the downset's axis order.
"""
import os
import sys
import types
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from daedalus.api import _realization as RZ                                   # noqa: E402
import daedalus.engine.integration.time_domain.statespace as SS               # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    SS._clear_caches()
    yield
    SS._clear_caches()


def _hurwitz(rng, n, kind, cplx=False):
    """An ``n x n`` Hurwitz matrix: 'upper' / 'lower' triangular, or 'full'
    (a Schur basis); complex entries when ``cplx``."""
    a = rng.normal(size=(n, n)) * 0.5
    if cplx:
        a = a + 1j * rng.normal(size=(n, n)) * 0.5
    if kind == 'upper':
        a = np.triu(a, 1)
    elif kind == 'lower':
        a = np.tril(a, -1)
    d = -(0.5 + rng.random(n))
    a = a + np.diag(d)
    if kind == 'full':
        a = a - (max(np.linalg.eigvals(a).real) + 0.4) * np.eye(n)
    return a


def _entry(rng, n, kind, cplx=False):
    dt = complex if cplx else float
    return SS._EntryOps(types.SimpleNamespace(
        a=_hurwitz(rng, n, kind, cplx), b=rng.normal(size=n),
        c=rng.normal(size=n), n_states=n), dt)


def _all_splits(q):
    return [(d, k) for d in range(q) for k in range(1, q - d + 1)]


SHAPES = [((3,), 'full'), ((2, 3), 'upper'), ((3, 1, 4), 'lower'),
          ((2, 2, 2), 'full'), ((3, 2, 1, 3), 'mixed'), ((2, 3, 2, 2), 'mixed'),
          ((1, 1), 'upper'), ((4, 3, 3), 'full')]


def _ents(rng, shape, kind, cplx=False):
    kinds = ['upper', 'lower', 'full']
    out = []
    for i, n in enumerate(shape):
        k = kinds[i % 3] if kind == 'mixed' else kind
        out.append(_entry(rng, n, k, cplx))
    return tuple(out)


@pytest.mark.parametrize('cplx', [False, True])
@pytest.mark.parametrize('shape,kind', SHAPES)
def test_structured_solve_every_split_vs_dense(shape, kind, cplx):
    rng = np.random.default_rng(zlib.crc32(repr((shape, kind, cplx)).encode()))
    ents = _ents(rng, shape, kind, cplx)
    dt = complex if cplx else float
    M = SS._kron_sum_dense(ents, dt)
    r = rng.normal(size=shape) + (1j * rng.normal(size=shape) if cplx else 0)
    ref = np.linalg.solve(M, -np.ravel(r)).reshape(shape)
    q = sum(1 for n in shape if n > 1)
    for split in _all_splits(q) or [None]:
        sd = SS._SolveData(ents, not cplx)
        if split is not None:
            sd._split = split
        y, rho = sd.solve_neg(r, want_residual=True)
        assert y.shape == shape
        assert np.iscomplexobj(y) == cplx
        err = np.abs(y - ref).max() / np.abs(ref).max()
        assert err <= 1e-13, (split, err)
        assert 0.0 <= rho <= 1e-14, (split, rho)
        # the residual against the dense Kronecker sum is as small
        res = -r - (M @ np.ravel(y)).reshape(shape)
        assert np.abs(res).max() <= 1e-14 * np.abs(r).max(), split
        # the group form of ``M y`` (a leaf-only split) or the per-axis one
        My = sd.apply_M(y)
        assert np.abs(My - (M @ np.ravel(y)).reshape(shape)).max() <= (
            1e-14 * np.abs(M).max() * np.abs(y).max() * M.shape[0])


@pytest.mark.parametrize('shape,kind', SHAPES)
def test_shifted_solve_vs_dense(shape, kind):
    rng = np.random.default_rng(7 + len(shape))
    ents = _ents(rng, shape, kind)
    M = SS._kron_sum_dense(ents, complex)
    z = 0.3 + 1.7j
    r = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ref = np.linalg.solve(M - z * np.eye(M.shape[0]),
                          -np.ravel(r)).reshape(shape)
    q = sum(1 for n in shape if n > 1)
    for split in _all_splits(q) or [None]:
        sd = SS._SolveData(ents, True)
        if split is not None:
            sd._split = split
        y = sd.solve_shifted(r, z)
        assert np.abs(y - ref).max() <= 1e-13 * np.abs(ref).max(), split


def test_shift_at_an_eigenvalue_raises():
    rng = np.random.default_rng(3)
    ents = (_entry(rng, 1, 'upper'), _entry(rng, 3, 'upper'))
    sd = SS._SolveData(ents, True)
    z = complex(sd.lam.ravel()[1])
    with pytest.raises(ZeroDivisionError):
        sd.solve_shifted(np.ones(sd.shape), z)


def test_split_plan_shapes():
    # small blocks: one Sylvester leaf; large ones back-substitute over
    # leading axes; every side within STRUCT_GROUP_MAX
    assert SS._split_plan((3,)) == (0, 1)
    assert SS._split_plan((3, 3, 3, 3, 3, 3))[0] == 0
    for shape in [(18, 18, 18, 18), (40, 40), (3,) * 10, (700,), (25, 30, 2)]:
        d, k = SS._split_plan(shape)
        tail = shape[d:]
        na, nb = int(np.prod(tail[:k])), int(np.prod(tail[k:]))
        assert 0 <= d < len(shape) and 1 <= k <= len(tail)
        assert max(na, nb) <= SS.STRUCT_GROUP_MAX or len(tail) == 1
    assert SS._split_plan((18, 18, 18, 18))[0] >= 1


def test_large_block_structured_matches_per_axis_jacobi():
    """A block far beyond a dense solve (9^4 = 6561 entries): the
    structured solve against the exact Jacobi sweeps on the nilpotent part
    (operation for operation the back substitution)."""
    rng = np.random.default_rng(11)
    ents = tuple(_entry(rng, 9, k) for k in ('full', 'upper', 'lower', 'full'))
    sd = SS._SolveData(ents, True)
    r = rng.normal(size=sd.shape)
    y, rho = sd.solve_neg(r, want_residual=True)
    assert sd._split[0] >= 1            # back substitution over a lead axis
    rt = r.astype(complex)
    for ax, e in enumerate(ents):
        rt = e.to_basis(rt, ax)
    yt = -rt / sd.lam
    for _ in range(sum(e.n - 1 for e in ents)):
        acc = -rt
        for ax, e in enumerate(ents):
            acc = acc - SS._mode(yt, e.Nup, ax)
        yt = acc / sd.lam
    for ax, e in enumerate(ents):
        yt = e.from_basis(yt, ax)
    assert np.abs(y - yt.real).max() <= 1e-13 * np.abs(yt).max()
    assert rho <= 1e-14


# ── factorised stationary states ─────────────────────────────────────────

def _model(rng):
    """Entries (i, i) of mixed sizes and kinds (Schur, triangular)."""
    spec = [(2, 'full'), (3, 'upper'), (2, 'lower'), (3, 'full'), (2, 'full'),
            (1, 'upper')]
    ents = {}
    for i, (n, kind) in enumerate(spec):
        ents[(i, i)] = RZ.EntryRealization(
            a=_hurwitz(rng, n, kind), b=rng.normal(size=n),
            c=rng.normal(size=n), d=0.0, n_states=n)
    return SS._ModelOps(types.SimpleNamespace(A=np.zeros((1, 1)),
                                              entries=ents))


def _subset(model):
    # vertices 0, 1, 2, 3; one free external time tau.  0 -> 2 (e2),
    # 2 -> 3 (e5); 1 alone.  Downset {0, 1, 2}: parts {0, 2} (active e0, e3)
    # and {1} (active e1, e4), interleaved in the downset's order
    # (0, 1, 3, 4)
    rows = [([-1.0, 0.0, 0.0, 0.0], [0.0], 0.0),     # e0: 0 -> time 0
            ([0.0, -1.0, 0.0, 0.0], [1.0], 0.0),     # e1: 1 -> tau
            ([-1.0, 0.0, 1.0, 0.0], [0.0], 0.0),     # e2: 0 -> 2
            ([0.0, 0.0, -1.0, 0.0], [0.0], 0.0),     # e3: 2 -> time 0
            ([0.0, -1.0, 0.0, 0.0], [0.0], 0.0),     # e4: 1 -> time 0
            ([0.0, 0.0, -1.0, 1.0], [0.0], 0.0),     # e5: 2 -> 3
            ]
    ents = [model.entry(i, i) for i in range(5)] + [model.entry(5, 5)]
    rows.append(([0.0, 0.0, 0.0, -1.0], [1.0], 0.0))  # e6: 3 -> tau
    ents.append(model.entry(5, 5))
    return SS.SubsetSS(model, ents, rows, 4, 1)


def test_factorised_stationary_states_match_solved(monkeypatch):
    rng = np.random.default_rng(5)
    model = _model(rng)
    sub = _subset(model)
    C = SS._counters()
    f0 = C.get('ss_stationary_factored', 0)
    xf = sub.stationary()
    n_fac = SS._counters().get('ss_stationary_factored', 0) - f0
    assert n_fac >= 3          # {0,1}, {0,1,2}, {0,1,2,3} at least
    assert sub._parts(frozenset({0, 1, 2})) == [frozenset({0, 2}),
                                                frozenset({1})]
    assert sub._parts(frozenset({0, 2})) is None
    rho_f = sub.rho
    vals_f = [sub.evaluate([t]) for t in (0.8, -0.5, 1.9)]

    monkeypatch.setattr(SS, 'STATIONARY_FACTORISE', False)
    sub2 = _subset(model)
    xs = sub2.stationary()
    vals_s = [sub2.evaluate([t]) for t in (0.8, -0.5, 1.9)]
    assert set(xf) == set(xs)
    for J in xs:
        assert xf[J].shape == xs[J].shape, J
        scale = np.abs(xs[J]).max()
        assert np.abs(xf[J] - xs[J]).max() <= 1e-13 * scale, J
    for a, b in zip(vals_f, vals_s):
        assert abs(a - b) <= 1e-13 * abs(b)
    # the product's residual estimate is the parts' summed: same order
    assert 0.0 <= rho_f <= 1e-13 and 0.0 <= sub2.rho <= 1e-13
