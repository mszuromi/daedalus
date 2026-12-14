"""Diagrams that are exactly 0 at the parameter values (the mean-field saddle
included) are left out before the classification and Phase J.

``final_integral.saddle_zero_filter`` picks, before
``classify_coefficient_factors``, the typed diagrams with a vertex
coefficient that is structurally 0 once the symbols whose value is exactly
0 are set to 0 (``2*g*ystar`` at ``ystar = 0``).  Phase J would return each
of them through its zero-prefactor exit; ``compute_cumulants`` keeps them in
``result['diagrams']`` (classified on first read) and in the per-diagram
groups of ``phase_j_by_ell`` (a zero contribution), so every value and every
per-diagram record is the one without the early drop, bit for bit.

The early drop is switched off here by replacing ``saddle_zero_filter`` with
a function returning ``None`` (the run then classifies every diagram and the
zero exit takes them, as before).  Every run here passes
``prune_zero_vertices=False``, so the typing builds the zero diagrams and
this filter is what leaves them out (``tests/test_zero_vertex_typing.py``
covers the runs that never build them).
"""
from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import daedalus.api.compute as AC
import daedalus.engine.integration.time_domain.final_integral as FI
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE

_TAU = np.array([-1.3, 0.0, 0.25, 2.2])
_PTS = [(0.0, 0.37), (0.0, -1.9), (0.0, 0.0)]


def _cross_quartic(h=None):
    """dx = (-a x - g x y^2 [+ h]) dt + noise, dy = (-b y - g x^2 y) dt + noise:
    saddle (0, 0) without ``h``; with ``h`` only y* = 0."""
    b = (SDE('cross quartic (test)' + (' driven' if h is not None else ''))
         .parameter('a', default=1.0, domain='positive')
         .parameter('b', default=1.01, domain='positive')
         .parameter('g', default=0.1)
         .parameter('Dx', default=1.0, domain='positive')
         .parameter('Dy', default=1.0, domain='positive'))
    if h is not None:
        b = b.parameter('h', default=h)
    return (b.field('x').field('y')
            .drift('x', '-a*x - g*x*y^2' + (' + h' if h is not None else ''))
            .drift('y', '-b*y - g*x^2*y')
            .noise('xi', Gaussian(var='2*Dx'), into={'x': 1})
            .noise('eta', Gaussian(var='2*Dy'), into={'y': 1}).build())


def _driven_quartic():
    """One field, nonzero saddle: no parameter value is 0, nothing drops."""
    return (SDE('driven quartic (test)')
            .parameter('mu', default=1.0, domain='positive')
            .parameter('eps', default=0.02, domain='positive')
            .parameter('D', default=1.0, domain='positive')
            .parameter('h', default=0.7)
            .field('x').drift('x', '-mu*x - eps*x^3 + h')
            .noise('xi', Gaussian(var='2*D'), into={'x': 1}).build())


def _run(model, max_ell, drop=True, monkeypatch=None):
    if not drop:
        monkeypatch.setattr(FI, 'saddle_zero_filter',
                            lambda *a, **k: None)
    FI._reset_runtime_counters()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = AC.compute_cumulants(
                model, k=2, max_ell=max_ell, external_fields=[('dx', 1)] * 2,
                tau_grid=_TAU, use_cache=True, parallel=False, verbose=False,
                prune_zero_vertices=False)
    finally:
        if not drop:
            monkeypatch.undo()
    return res, FI._RUNTIME_COUNTERS.get('setup_zero_exit', 0)


def _bits(a):
    return np.asarray(a, dtype=complex).tobytes()


def _per_diagram(res):
    out = {}
    for ell, pj in res['phase_j_by_ell'].items():
        groups = pj['groups']
        meta = [(g['kernel_id'], g['loop_number'], g['handled_by'],
                 g['representation'], g['n_delta_contributions'],
                 tuple(g['subset_evaluators']), tuple(g['subset_m_values']))
                for g in groups]
        vals = _bits([[g['contribution'](*p) for p in _PTS] for g in groups])
        rows, nums = pj['eval_per_diagram_batch'](_PTS, parallel=False)
        out[ell] = (meta, vals, _bits(rows), list(nums),
                    list(pj['skipped_kernel_ids']))
    return out


def _assert_same_run(on, off):
    assert _bits(on['C_tau']) == _bits(off['C_tau'])
    assert sorted(on['C_tau_by_ell']) == sorted(off['C_tau_by_ell'])
    for ell in off['C_tau_by_ell']:
        assert _bits(on['C_tau_by_ell'][ell]) == _bits(off['C_tau_by_ell'][ell])
        assert (_bits([on['total_C_by_ell'][ell](*p) for p in _PTS])
                == _bits([off['total_C_by_ell'][ell](*p) for p in _PTS]))
    assert _per_diagram(on) == _per_diagram(off)
    # the records: same diagrams, same order, same classification (the
    # dropped ones classified on this first read)
    assert len(on['diagrams']) == len(off['diagrams'])
    for r_on, r_off in zip(on['diagrams'], off['diagrams']):
        assert list(r_on.keys()) == list(r_off.keys())
        assert r_on['ell'] == r_off['ell']
        assert r_on['dedup_class_size'] == r_off['dedup_class_size']
        assert r_on['multiplicity'] == r_off['multiplicity']
        assert bool(FI.SR(r_on['combined_prefactor'])
                    == FI.SR(r_off['combined_prefactor']))
    assert len(on['kernel_groups']) == len(off['kernel_groups'])
    for g_on, g_off in zip(on['kernel_groups'], off['kernel_groups']):
        assert bool(FI.SR(g_on['combined_prefactor'])
                    == FI.SR(g_off['combined_prefactor']))


@pytest.mark.parametrize('h,dropped', [(None, {0: 0, 1: 287}),
                                       (0.4, {0: 0, 1: 213})])
def test_zero_saddle_diagrams_dropped_bit_identical(monkeypatch, h, dropped):
    model = _cross_quartic(h)
    _run(model, 1)                                   # warm the disk cache
    on, exits_on = _run(model, 1)
    off, exits_off = _run(model, 1, drop=False, monkeypatch=monkeypatch)
    assert on['phase_j_engine']['zero_diagrams_dropped'] == dropped
    assert off['phase_j_engine']['zero_diagrams_dropped'] == {0: 0, 1: 0}
    # every diagram the zero exit took is now dropped before it
    assert exits_off == sum(dropped.values()) and exits_on == 0
    _assert_same_run(on, off)
    # each dropped record's prefactor is exactly 0 at the run's values
    zeros = [r for r in on['diagrams']
             if FI._prefactor_exact_zero(r['combined_prefactor'],
                                         on['num_params'])]
    assert len(zeros) == sum(dropped.values())


def test_nonzero_saddle_drops_nothing(monkeypatch):
    model = _driven_quartic()
    on, _ = _run(model, 2)
    off, _ = _run(model, 2, drop=False, monkeypatch=monkeypatch)
    assert set(on['phase_j_engine']['zero_diagrams_dropped'].values()) == {0}
    # the saddle is not 0, nor is any other value of the run
    assert all(complex(v) != 0 for v in on['num_params'].values())
    _assert_same_run(on, off)


def test_structural_zero_is_exact():
    SR = FI.SR
    x, y, g = SR.var('x_sz y_sz g_sz')
    zero = {'x_sz', 'y_sz'}
    assert FI._structural_zero(2 * g * y, zero)
    assert FI._structural_zero(g * x ** 2, zero)
    assert FI._structural_zero(g * (x + 3 * y), zero)
    assert FI._structural_zero(SR(0), zero)
    assert not FI._structural_zero(g * (x + 1), zero)
    assert not FI._structural_zero(g / x, zero)       # a pole, not a zero
    assert not FI._structural_zero(g, zero)
    # a cancellation of nonzero values (two symbols that happen to be equal)
    # is never taken as a zero
    k = SR.var('k_sz')
    assert not FI._structural_zero(g - k - g * x, zero)


def test_filter_off_without_zero_values_or_with_a_subset_hook(monkeypatch):
    pd = {'pole_vals': [-1.0], 'C_mats': [np.eye(1)]}
    ext = [('dx', 1)] * 2
    assert FI.saddle_zero_filter(pd, {FI.SR.var('a_sz'): 1.0}, ext) is None
    assert FI.saddle_zero_filter(pd, {}, ext) is None
    zero = {FI.SR.var('xs_sz'): 0.0}
    assert FI.saddle_zero_filter(pd, zero, None) is None
    assert FI.saddle_zero_filter(dict(pd, pole_vals=[]), zero, ext) is None
    assert FI.saddle_zero_filter(pd, zero, ext) is not None
    monkeypatch.setattr(FI, '_SUBSET_HOOK', lambda payload: None)
    assert FI.saddle_zero_filter(pd, zero, ext) is None


def _run_kw(model, drop, monkeypatch, **kw):
    if not drop:
        monkeypatch.setattr(FI, 'saddle_zero_filter', lambda *a, **k: None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return AC.compute_cumulants(
                model, k=2, max_ell=1, tau_grid=_TAU, use_cache=True,
                parallel=False, verbose=False, prune_zero_vertices=False,
                **kw)
    finally:
        if not drop:
            monkeypatch.undo()


@pytest.mark.parametrize('h,ext', [(0.4, [('dx', 1)] * 2),
                                   (None, [('dx', 1), ('dy', 1)])])
def test_discard_mode_releases_the_dropped_diagrams_too(monkeypatch, h, ext):
    """Under evaluate-and-discard the dropped diagrams look released, as the
    zero exit's were; an ell whose diagrams are all 0 (``<x y>`` at a zero
    saddle) keeps one in Phase J, so it refuses off the points as before."""
    model = _cross_quartic(h)
    on = _run_kw(model, True, monkeypatch, external_fields=ext,
                 discard=True)
    off = _run_kw(model, False, monkeypatch, external_fields=ext,
                  discard=True)
    assert sum(on['phase_j_engine']['zero_diagrams_dropped'].values()) > 0
    assert _bits(on['C_tau']) == _bits(off['C_tau'])
    for ell, pj_off in off['phase_j_by_ell'].items():
        pj_on = on['phase_j_by_ell'][ell]
        assert _bits(on['C_tau_by_ell'][ell]) == _bits(off['C_tau_by_ell'][ell])
        assert ([(g['kernel_id'], getattr(g['contribution'], 'discarded', False))
                 for g in pj_on['groups']]
                == [(g['kernel_id'], getattr(g['contribution'], 'discarded', False))
                    for g in pj_off['groups']])
        for key in ('diagrams', 'refunded', 'kept_for_delta', 'switched_at'):
            assert pj_on['discard'][key] == pj_off['discard'][key], key
        rows_on, nums_on = pj_on['eval_per_diagram_batch'](
            [(0.0, t) for t in _TAU[:2]])
        rows_off, nums_off = pj_off['eval_per_diagram_batch'](
            [(0.0, t) for t in _TAU[:2]])
        assert _bits(rows_on) == _bits(rows_off) and nums_on == nums_off
        for res in (on, off):                    # off the points: refused
            with pytest.raises(Exception, match='discard'):
                res['phase_j_by_ell'][ell]['total_C'](0.0, 0.123)
