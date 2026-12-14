"""The vertex and source types that are exactly 0 at the parameter values are
left out before the typing (``compute_cumulants(prune_zero_vertices=True)``,
the default).

``final_integral.zero_vertex_types`` picks the types whose coefficient is
structurally 0 once the symbols whose value is exactly 0 are set to 0
(``2*g*ystar`` at ``ystar = 0``; the rule of ``saddle_zero_filter``), and
``enumerate_unique_diagrams`` types without them: the diagrams that use one
are never built.  Each of them is exactly 0, so every value is the one of
the full run (``prune_zero_vertices=False``) bit for bit; the records and
every per-diagram index cover the other diagrams only.  These tests compare
the two runs value by value and record by record: the records of the full
run that use no zero type, in their order, are the records of the pruned
run.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import daedalus as dd
import daedalus.api._diagrams as DG
import daedalus.api.compute as AC
import daedalus.engine.integration.time_domain.final_integral as FI
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE
from daedalus.engine.diagrams.symmetry import diagram_signature

_TAU = np.array([-1.3, 0.0, 0.25, 2.2])
_PTS2 = [(0.0, 0.37), (0.0, -1.9), (0.0, 0.0)]
_PTS3 = [(0.0, 0.3, -0.5), (0.0, 1.1, 0.2), (0.0, 0.0, 0.0)]


# ── models ──────────────────────────────────────────────────────────────────

def _cross_quartic(h=None, c=None, tag=''):
    """dx = (-a x - g x y^2 [- c x^3] [+ h]) dt + noise,
    dy = (-b y - g x^2 y) dt + noise: saddle (0, 0) without ``h``; with
    ``h`` only y* = 0."""
    name = 'zx cross quartic' + tag
    b = (SDE(name)
         .parameter('a', default=1.0, domain='positive')
         .parameter('b', default=1.01, domain='positive')
         .parameter('g', default=0.1)
         .parameter('Dx', default=1.0, domain='positive')
         .parameter('Dy', default=1.0, domain='positive'))
    drift_x = '-a*x - g*x*y^2'
    if c is not None:
        b = b.parameter('c', default=c)
        drift_x += ' - c*x^3'
    if h is not None:
        b = b.parameter('h', default=h)
        drift_x += ' + h'
    return (b.field('x').field('y')
            .drift('x', drift_x)
            .drift('y', '-b*y - g*x^2*y')
            .noise('xi', Gaussian(var='2*Dx'), into={'x': 1})
            .noise('eta', Gaussian(var='2*Dy'), into={'y': 1}).build())


def _o_n(n):
    """O(N) quartic, k_i = 1 + 0.5 i, g = 0.1, noise variance 2."""
    sde = SDE(f'zx O(N) N={n}').parameter('g', default=0.1)
    names = [f'x{i}' for i in range(n)]
    for i in range(n):
        sde = sde.parameter(f'k{i}', default=1 + 0.5 * i, domain='positive')
    for nm in names:
        sde = sde.field(nm)
    r2 = ' + '.join(f'{nm}^2' for nm in names)
    for i, nm in enumerate(names):
        sde = sde.drift(nm, f'-k{i}*{nm} - g*{nm}*({r2})')
    for i, nm in enumerate(names):
        sde = sde.noise(f'xi{i}', Gaussian(var='2'), into={nm: 1})
    return sde.build()


def _driven_quartic(h=0.7, tag=''):
    """One field, a saddle that is not 0."""
    return (SDE('zx driven quartic' + tag)
            .parameter('mu', default=1.0, domain='positive')
            .parameter('eps', default=0.02, domain='positive')
            .parameter('D', default=1.0, domain='positive')
            .parameter('h', default=h)
            .field('x').drift('x', '-mu*x - eps*x^3 + h')
            .noise('xi', Gaussian(var='2*D'), into={'x': 1}).build())


def _multiplicative():
    """Multiplicative noise 2 D (1 + s x^2) at the saddle x* = 0: its source
    type proportional to x* is 0."""
    return (SDE('zx multiplicative quartic')
            .parameter('mu', default=1.0, domain='positive')
            .parameter('eps', default=0.05, domain='positive')
            .parameter('D', default=1.0, domain='positive')
            .parameter('s', default=0.3, domain='positive')
            .field('x').drift('x', '-mu*x - eps*x^3')
            .noise('W', Gaussian(var='2*D*(1 + s*x^2)'), couples={'x': 1})
            .build())


def _cross_quartic_driven_both(h):
    """The cross quartic driven on both fields: a saddle with x*, y* of the
    order of ``h`` (not 0)."""
    return (SDE(f'zx cross quartic both driven {h:g}')
            .parameter('a', default=1.0, domain='positive')
            .parameter('b', default=1.01, domain='positive')
            .parameter('g', default=0.1)
            .parameter('h', default=h)
            .field('x').field('y')
            .drift('x', '-a*x - g*x*y^2 + h')
            .drift('y', '-b*y - g*x^2*y + h')
            .noise('xi', Gaussian(var='2'), into={'x': 1})
            .noise('eta', Gaussian(var='2'), into={'y': 1}).build())


def _cross_noise():
    """The cross quartic with a multiplicative noise ``W`` (variance
    ``s x^2``) into both fields: at x* = 0 its vertices and its noise source
    ``x~ y~`` (coefficient proportional to ``x*^2``) are 0."""
    return (SDE('zx cross noise')
            .parameter('a', default=1.0, domain='positive')
            .parameter('b', default=1.01, domain='positive')
            .parameter('g', default=0.1)
            .parameter('s', default=0.3, domain='positive')
            .field('x').field('y')
            .drift('x', '-a*x - g*x*y^2').drift('y', '-b*y - g*x^2*y')
            .noise('xi', Gaussian(var='2'), into={'x': 1})
            .noise('eta', Gaussian(var='2'), into={'y': 1})
            .noise('W', Gaussian(var='s*x^2'), couples={'x': 1, 'y': 1})
            .build())


def _ouq():
    return dd.load_model('ou_quartic')[0]


# ── runs and comparisons ────────────────────────────────────────────────────

def _run(model, k, ell, ext, prune, **kw):
    kw.setdefault('tau_grid', _TAU)
    with contextlib.redirect_stdout(io.StringIO()):
        return AC.compute_cumulants(
            model, k=k, max_ell=ell, external_fields=ext, use_cache=True,
            parallel=False, verbose=False, prune_zero_vertices=prune, **kw)


def _bits(a):
    return np.asarray(a, dtype=complex).tobytes()


def _uses_zero_type(rec, sigs):
    return any(FI.type_signature(t) in sigs
               for t in rec['typed_diagram'].vertex_assignments.values())


def _uses_zero_entry(rec, entries):
    # propagator_indices: edge -> (resp, phys); entries are (phys, resp)
    return any((pi, ri) in entries for ri, pi in
               rec['typed_diagram'].propagator_indices.values())


def _left_out(on):
    sigs = {FI.type_signature(t) for t in on['zero_vertex_types']}
    entries = {tuple(e) for e in on.get('zero_propagator_entries') or ()}
    return lambda r: _uses_zero_type(r, sigs) or _uses_zero_entry(r, entries)


def _positions(on, off):
    """Per ell: the index, among the full run's records of that ell, of each
    record of the pruned run (the full records that use no zero type and no
    zero propagator entry)."""
    out = _left_out(on)
    pos, n_zero = {}, {}
    for ell in sorted({r['ell'] for r in off['diagrams']}):
        recs = [r for r in off['diagrams'] if r['ell'] == ell]
        pos[ell] = [i for i, r in enumerate(recs) if not out(r)]
        n_zero[ell] = len(recs) - len(pos[ell])
    return pos, n_zero, out


def _cols(pj):
    return [g['kernel_id'] for g in pj['groups']
            if g.get('contribution') is not None]


def _assert_pruned_equals_full(on, off, pts, per_diagram=True,
                               vertex_rule=True):
    """``on`` (pruned) against ``off`` (every diagram): the same values bit
    for bit, and the pruned run's records / groups / indices are the full
    run's that use no zero type, renumbered."""
    assert off['zero_vertex_types'] == []
    assert off['zero_propagator_entries'] == []
    # what the saddle-zero filter would drop is exactly what was not built
    # for a zero vertex type (a diagram left out for a zero propagator entry
    # only is integrated to 0 by the full run: its eval column, below)
    pos, n_zero, out = _positions(on, off)
    if vertex_rule:
        _assert_vertex_rule(on, off, pos)
    # values
    return _assert_values_and_records(on, off, pts, pos, out, per_diagram)


def _assert_vertex_rule(on, off, pos):
    """The saddle-zero filter drops nothing in the pruned run, and the full
    run's diagrams with a zero type are exactly those it drops (plus one
    kept per ell whose diagrams are all 0), each exactly 0."""
    assert set(on['phase_j_engine']['zero_diagrams_dropped'].values()) <= {0}
    sigs = {FI.type_signature(t) for t in on['zero_vertex_types']}
    by_type = {}
    for r in off['diagrams']:
        by_type[r['ell']] = by_type.get(r['ell'], 0) + _uses_zero_type(r, sigs)
    n_all_zero_ells = sum(
        1 for ell, p in pos.items()
        if by_type.get(ell) and by_type[ell] == len(
            [r for r in off['diagrams'] if r['ell'] == ell]))
    assert (sum(by_type.values())
            == sum(off['phase_j_engine']['zero_diagrams_dropped'].values())
            + n_all_zero_ells)
    # each diagram left out for a zero type is exactly 0 (a sample on the
    # large runs: the full run classifies a zero record on its first read)
    zero_recs = [r for r in off['diagrams'] if _uses_zero_type(r, sigs)]
    for r in zero_recs[::max(1, len(zero_recs) // 500)]:
        assert FI._prefactor_exact_zero(r['combined_prefactor'],
                                        off['num_params'])


def _assert_values_and_records(on, off, pts, pos, out, per_diagram):
    if off.get('C_tau') is not None:
        assert _bits(on['C_tau']) == _bits(off['C_tau'])
    assert sorted(on['total_C_by_ell']) == sorted(off['total_C_by_ell'])
    for ell in off['total_C_by_ell']:
        if off.get('C_tau_by_ell', {}).get(ell) is not None:
            assert (_bits(on['C_tau_by_ell'][ell])
                    == _bits(off['C_tau_by_ell'][ell]))
        assert (_bits([on['total_C_by_ell'][ell](*p) for p in pts])
                == _bits([off['total_C_by_ell'][ell](*p) for p in pts]))
    # records: the full run's minus the zero ones, in order
    kept = [r for r in off['diagrams'] if not out(r)]
    assert len(on['diagrams']) == len(kept) == len(on['kernel_groups'])
    for a, b in zip(on['diagrams'], kept):
        assert a['ell'] == b['ell']
        assert a['dedup_class_size'] == b['dedup_class_size']
        assert a['multiplicity'] == b['multiplicity']
        assert bool(FI.SR(a['combined_prefactor'])
                    == FI.SR(b['combined_prefactor']))
        assert (diagram_signature(a['typed_diagram'])
                == diagram_signature(b['typed_diagram']))
    if not per_diagram:
        return pos
    # per-diagram groups and indices
    for ell, pj_off in off['phase_j_by_ell'].items():
        pj_on = on['phase_j_by_ell'].get(ell)
        p = pos.get(ell, [])
        if not p:
            # every diagram of this ell is 0: none built, the exact 0
            assert pj_on is None
            assert all(_bits(on['total_C_by_ell'][ell](*q)) == _bits(0j)
                       for q in pts)
            continue
        groups_on, groups_off = pj_on['groups'], pj_off['groups']
        assert len(groups_on) == len(p)
        for j, g in enumerate(groups_on):
            h = groups_off[p[j]]
            assert g['kernel_id'] == j and h['kernel_id'] == p[j]
            for key in ('loop_number', 'handled_by', 'representation',
                        'n_delta_contributions'):
                assert g[key] == h[key], key
            assert (tuple(g['subset_evaluators'])
                    == tuple(h['subset_evaluators']))
            assert (_bits([g['contribution'](*q) for q in pts])
                    == _bits([h['contribution'](*q) for q in pts]))
        # the round trip: a group's kernel_id names its own record
        recs_on = [r for r in on['diagrams'] if r['ell'] == ell]
        recs_off = [r for r in off['diagrams'] if r['ell'] == ell]
        for g in groups_on:
            assert (diagram_signature(recs_on[g['kernel_id']]['typed_diagram'])
                    == diagram_signature(
                        recs_off[p[g['kernel_id']]]['typed_diagram']))
        assert ([p[i] for i in pj_on.get('skipped_kernel_ids') or []]
                == list(pj_off.get('skipped_kernel_ids') or []))
        for key in ('delta_contributions', 'delta_contributions_multi'):
            d_on = [p[d['diagram_index']] for d in pj_on.get(key) or []]
            d_off = [d['diagram_index'] for d in pj_off.get(key) or []]
            assert d_on == d_off, key
            for d in pj_on.get(key) or []:
                rec = recs_on[d['diagram_index']]
                assert rec['ell'] == ell
        # eval_per_diagram_batch: the full run's columns of the kept
        # diagrams; the others are 0
        rows_on, nums_on = pj_on['eval_per_diagram_batch'](pts,
                                                           parallel=False)
        rows_off, nums_off = pj_off['eval_per_diagram_batch'](pts,
                                                              parallel=False)
        c_on, c_off = _cols(pj_on), _cols(pj_off)
        want = [c_off.index(p[i]) for i in c_on]
        rest = [c for c, kid in enumerate(c_off) if kid not in set(p)]
        assert _bits(rows_on) == _bits([[row[c] for c in want]
                                        for row in rows_off])
        assert all(row[c] == 0 for row in rows_off for c in rest)
        assert list(nums_on) == [nums_off[c] for c in want]
    return pos


# ── 1. bit identity ─────────────────────────────────────────────────────────

_CASES = {
    'two_field_l2': (lambda: _cross_quartic(), 2, 2, [('dx', 1)] * 2, {}),
    'o_n2_l1': (lambda: _o_n(2), 2, 1, [('dx0', 1)] * 2, {}),
    'ouq_k2_l2': (_ouq, 2, 2, [('dx', 1)] * 2, {}),
    'ouq_k4_l1': (_ouq, 4, 1, [('dx', 1)] * 4,
                  {'tau_grid': None, 'points': [(0.0, 0.3, -0.5, 1.2),
                                                (0.0, 0.0, 0.0, 0.0)]}),
    'mixed_k3_driven': (lambda: _cross_quartic(h=0.4, tag=' h'), 3, 1,
                        [('dx', 1), ('dy', 1), ('dy', 1)],
                        {'tau_grid': None, 'points': _PTS3}),
    'multiplicative_noise': (_multiplicative, 2, 1, [('dx', 1)] * 2, {}),
    'multiplicative_cross_noise': (_cross_noise, 2, 1,
                                   [('dx', 1), ('dy', 1)], {}),
    'zero_user_parameter': (lambda: _cross_quartic(h=0.4, c=0.0, tag=' c0'),
                            2, 1, [('dx', 1)] * 2, {}),
}


#: the cases whose off-diagonal propagator entry is 0 at the saddle only
#: (proportional to x* y* or x0* x1*): no edge is typed with it
_EDGE_CASES = {'two_field_l2', 'o_n2_l1', 'mixed_k3_driven',
               'multiplicative_cross_noise', 'zero_user_parameter'}


@pytest.mark.parametrize('case', sorted(_CASES))
def test_pruned_run_is_the_full_run_without_the_zero_diagrams(case):
    build, k, ell, ext, kw = _CASES[case]
    model = build()
    on = _run(model, k, ell, ext, True, **kw)
    off = _run(model, k, ell, ext, False, **kw)
    assert on['zero_vertex_types'], 'nothing pruned'
    assert len(on['diagrams']) < len(off['diagrams'])
    if case in _EDGE_CASES:
        assert sorted(map(tuple, on['zero_propagator_entries'])) == [
            (0, 1), (1, 0)]
    # no entry is skipped by integrate_diagram's δ threshold alone here
    assert on['phase_j_engine']['zero_propagator_entries_threshold_only'] == []
    pts = (kw.get('points') if k >= 3 else _PTS2)
    _assert_pruned_equals_full(on, off, [tuple(p) for p in pts])


def test_multiplicative_noise_prunes_its_vertex_and_source_types():
    on = _run(_multiplicative(), 2, 1, [('dx', 1)] * 2, True)
    # 2 D s x* x~^2 dx: a vertex (one physical leg in)
    assert any(len(t.response_legs) == 2
               for t in on['zero_vertex_types']), on['zero_vertex_types']
    on = _run(_cross_noise(), 2, 1, [('dx', 1), ('dy', 1)], True)
    kinds = {type(t).__name__ for t in on['zero_vertex_types']}
    assert 'SourceType' in kinds, kinds


def test_zero_user_parameter_prunes_its_vertices():
    on = _run(_cross_quartic(h=0.4, c=0.0, tag=' c0'), 2, 1,
              [('dx', 1)] * 2, True)
    # x* != 0 here: c x^3 (and 3 c x* x^2) are 0 because c is
    assert any('c' in [str(v) for v in FI.SR(t.coefficient).variables()]
               for t in on['zero_vertex_types'])


def test_zero_propagator_entries_alone_bit_identical(monkeypatch):
    """The edge mask by itself (no vertex type left out): O(N) N=2 to one
    loop and the two-field model, the off-diagonal entries 0 at the saddle
    only.  The pruned run has fewer diagrams; every value is the same."""
    monkeypatch.setattr(FI, 'zero_vertex_types', lambda *a, **k: [])
    for model, ext in ((_o_n(2), [('dx0', 1)] * 2),
                       (_cross_quartic(tag=' edges'), [('dx', 1)] * 2)):
        on = _run(model, 2, 1, ext, True)
        off = _run(model, 2, 1, ext, False)
        assert on['zero_vertex_types'] == []
        assert sorted(map(tuple, on['zero_propagator_entries'])) == [
            (0, 1), (1, 0)]
        assert len(on['diagrams']) < len(off['diagrams'])
        _assert_pruned_equals_full(on, off, _PTS2, vertex_rule=False)


def test_near_zero_saddle_prunes_no_edge():
    """A drive giving a saddle of order 1e-10 on both fields: no value is 0,
    so neither a type nor a propagator entry is left out."""
    model = _cross_quartic_driven_both(1e-10)
    on = _run(model, 2, 1, [('dx', 1)] * 2, True)
    off = _run(model, 2, 1, [('dx', 1)] * 2, False)
    sad = [complex(v) for k_, v in on['num_params'].items()
           if 'star' in str(k_)]
    assert sad and all(0 < abs(v) < 1e-8 for v in sad)
    assert on['zero_vertex_types'] == [] == on['zero_propagator_entries']
    assert len(on['diagrams']) == len(off['diagrams'])
    _assert_pruned_equals_full(on, off, _PTS2)


def _stage_names(monkeypatch):
    seen = {'load': [], 'save': []}
    orig_load, orig_save = DG.PipelineCache.load, DG.PipelineCache.save

    def load(self, stage, *a, **kw):
        seen['load'].append(stage)
        return orig_load(self, stage, *a, **kw)

    def save(self, stage, *a, **kw):
        seen['save'].append(stage)
        return orig_save(self, stage, *a, **kw)
    monkeypatch.setattr(DG.PipelineCache, 'load', load)
    monkeypatch.setattr(DG.PipelineCache, 'save', save)
    return seen


def _typed_names(seen):
    return [s for s in seen['load'] + seen['save']
            if s.startswith('unique_typed_')]


@pytest.mark.parametrize('h', [0.7, 1e-200])
def test_nonzero_saddle_prunes_nothing_and_keeps_the_cache_name(
        monkeypatch, h):
    model = _driven_quartic(h, tag=f' {h:g}')
    seen = _stage_names(monkeypatch)
    on = _run(model, 2, 2, [('dx', 1)] * 2, True)
    names = _typed_names(seen)
    assert names and not any('_zx' in s for s in names)
    off = _run(model, 2, 2, [('dx', 1)] * 2, False)
    assert on['zero_vertex_types'] == [] and on['num_params']
    assert all(complex(v) != 0 for v in on['num_params'].values())
    assert len(on['diagrams']) == len(off['diagrams'])
    _assert_pruned_equals_full(on, off, _PTS2)


def test_discard_mode():
    """Evaluate-and-discard: the same values; the discard counts cover the
    diagrams that were built.  An ell whose every diagram is 0 (``<x y>`` at
    a zero saddle) has none: its value is the exact 0, also off the points
    (the full run refuses there, its diagrams being released)."""
    for ext in ([('dx', 1)] * 2, [('dx', 1), ('dy', 1)]):
        model = _cross_quartic(tag=' discard')
        on = _run(model, 2, 1, ext, True, discard=True)
        off = _run(model, 2, 1, ext, False, discard=True)
        assert on['zero_vertex_types']
        assert _bits(on['C_tau']) == _bits(off['C_tau'])
        pos, _, _ = _positions(on, off)
        pts = [(0.0, t) for t in _TAU[:2]]
        for ell, pj_off in off['phase_j_by_ell'].items():
            assert (_bits(on['C_tau_by_ell'][ell])
                    == _bits(off['C_tau_by_ell'][ell]))
            pj_on = on['phase_j_by_ell'].get(ell)
            if not pos[ell]:
                assert pj_on is None
                assert on['total_C_by_ell'][ell](0.0, 0.123) == 0
                continue
            rows_on, _ = pj_on['eval_per_diagram_batch'](pts)
            rows_off, _ = pj_off['eval_per_diagram_batch'](pts)
            c_on, c_off = _cols(pj_on), _cols(pj_off)
            want = [c_off.index(pos[ell][i]) for i in c_on]
            assert _bits(rows_on) == _bits([[row[c] for c in want]
                                            for row in rows_off])
            assert pj_on['discard']['diagrams'] == len(pos[ell])


def test_spectra_unchanged():
    model = _ouq()
    on = _run(model, 2, 1, [('dx', 1)] * 2, True, spectra=True,
              tau_grid=np.array([0.0]))
    off = _run(model, 2, 1, [('dx', 1)] * 2, False, spectra=True,
               tau_grid=np.array([0.0]))
    assert on['zero_vertex_types']
    s_on, s_off = on['spectra'], off['spectra']
    assert s_on.get('status') == s_off.get('status')
    n = 0
    for key, v in s_off.items():
        if isinstance(v, (int, float, complex, np.number, np.ndarray)):
            assert _bits(s_on[key]) == _bits(v), key
            n += 1
        elif isinstance(v, dict) and key.endswith('_by_ell'):
            for e, x in v.items():
                if isinstance(x, (int, float, complex, np.number,
                                  np.ndarray)):
                    assert _bits(s_on[key][e]) == _bits(x), (key, e)
                    n += 1
    assert n > 0


# ── 2. the symbolic route ───────────────────────────────────────────────────

def test_symbolic_cumulant_types_every_diagram(monkeypatch):
    import daedalus.api as API
    from daedalus.api import symbolic_loop as SL
    model = _ouq()
    ext = [('dx', 1)] * 2
    full = _run(model, 2, 1, ext, False, tau_grid=[0.0])
    pruned = _run(model, 2, 1, ext, True, tau_grid=[0.0])
    assert pruned['zero_vertex_types']
    refs = []
    orig = API.compute_cumulants

    def spy(*a, **kw):
        refs.append(orig(*a, **kw))
        return refs[-1]
    monkeypatch.setattr(API, 'compute_cumulants', spy)
    own = SL.symbolic_cumulant(model, 2, 1, external_fields=ext,
                               saddle='symbol')
    monkeypatch.undo()
    # its own reference run types every diagram
    assert len(refs) == 1 and refs[0]['zero_vertex_types'] == []
    assert len(refs[0]['diagrams']) == len(full['diagrams'])
    ref = SL.symbolic_cumulant(model, 2, 1, external_fields=ext,
                               result=full, saddle='symbol')
    for ell in (0, 1):
        assert own.by_ell[ell] == ref.by_ell[ell]
    # the saddle as a symbol needs the diagrams proportional to it
    with pytest.raises(SL.SymbolicLoopRefused) as e:
        SL.symbolic_cumulant(model, 2, 1, external_fields=ext,
                             result=pruned, saddle='symbol')
    assert e.value.reason == 'pruned_reference'
    # at the saddle's value 0 they are 0: the pruned reference serves
    num_p = SL.symbolic_cumulant(model, 2, 1, external_fields=ext,
                                 result=pruned, saddle='numeric')
    num_f = SL.symbolic_cumulant(model, 2, 1, external_fields=ext,
                                 result=full, saddle='numeric')
    for ell in (0, 1):
        assert num_p.by_ell[ell] == num_f.by_ell[ell]


# ── 3. cache isolation ──────────────────────────────────────────────────────

@pytest.mark.parametrize('first', [True, False])
def test_pruned_and_full_runs_never_share_a_cache_file(monkeypatch, first):
    model = _cross_quartic(tag=f' cache {first}')
    ext = [('dx', 1)] * 2
    seen = _stage_names(monkeypatch)
    for prune in (first, not first, first, not first):
        seen['load'].clear()
        seen['save'].clear()
        res = _run(model, 2, 1, ext, prune)
        names = _typed_names(seen)
        assert names
        if prune:
            assert res['zero_vertex_types'] and res['zero_propagator_entries']
            suffixes = {s[s.index('_zx'):] for s in names if '_zx' in s}
            assert len(suffixes) == 1 and len(names) == sum(
                '_zx' in s for s in names), names
        else:
            assert not any('_zx' in s for s in names), names


def test_digest_is_stable_and_order_free():
    model = _cross_quartic()
    res = _run(model, 2, 1, [('dx', 1)] * 2, True)
    zt = res['zero_vertex_types']
    assert len(zt) >= 2
    d = DG.excluded_types_digest(zt)
    assert d == DG.excluded_types_digest(list(reversed(zt)))
    assert d != DG.excluded_types_digest(zt[:-1])
    # the propagator entries count, by field name when the maps are given
    ent = [tuple(e) for e in res['zero_propagator_entries']]
    assert ent
    e1 = DG.excluded_types_digest(zt, ent)
    assert e1 != d and e1 == DG.excluded_types_digest(zt, ent[::-1])
    phys = {('dx', 1): 0, ('dy', 1): 1}
    resp = {('xt', 1): 0, ('yt', 1): 1}
    assert (DG.excluded_types_digest(zt, ent, resp, phys)
            != DG.excluded_types_digest(zt, ent))


# ── the rule ────────────────────────────────────────────────────────────────

def test_zero_vertex_types_is_conservative(monkeypatch):
    pd = {'pole_vals': [-1.0], 'C_mats': [np.eye(1)]}
    ext = [('dx', 1)] * 2
    xs, g = FI.SR.var('xs_zt g_zt')
    vals = {xs: 0.0, g: 0.1}

    class VT:                     # a stand-in vertex type
        def __init__(self, coeff, n=3):
            self.coefficient = coeff
            self.response_legs = [('xt', 1)]
            self.physical_legs = [('dx', 1)] * (n - 1)
    zero, fin = VT(2 * g * xs), VT(g)
    big = 10 ** 6
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, ext,
                                max_vertices=big) == []      # overflow guard
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, ext,
                                max_vertices=9) == [zero]
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, ext) == []
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, None,
                                max_vertices=9) == []
    assert FI.zero_vertex_types([zero, fin], [], dict(pd, pole_vals=[]),
                                vals, ext, max_vertices=9) == []
    # a type with a symbol without a value, or a time-dependent one: none
    u = FI.SR.var('u_zt')
    assert FI.zero_vertex_types([zero, VT(u)], [], pd, vals, ext,
                                max_vertices=9) == []
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, ext,
                                time_dependent_params=('g_',),
                                max_vertices=9) == []
    monkeypatch.setattr(FI, '_SUBSET_HOOK', lambda payload: None)
    assert FI.zero_vertex_types([zero, fin], [], pd, vals, ext,
                                max_vertices=9) == []
