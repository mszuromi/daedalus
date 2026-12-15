"""The state-space route's compiled per-ordering programs at k >= 3
(``statespace.SubsetSS._program``): the Wick permutations of one call taken
together (``SubsetSS.evaluate_perms``, ``PERM_BATCH_MIN``), the flat-array
path of scalar subsets against the einsum firings, the program cache
(``PROGRAM_CACHE_BYTES``, ``release_programs``) and the memory pre-pass's
charge for the programs (``ss_program_bytes``)."""
import gc
import importlib.util
import os
import sys
import threading

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from daedalus.api.compute import compute_cumulants                     # noqa: E402
from daedalus.api.noise import Gaussian                                # noqa: E402
from daedalus.api.sde import SDE                                       # noqa: E402
import daedalus.engine.integration.time_domain.statespace as SS        # noqa: E402

PTS4 = [[0.0, 0.3, 0.6, 0.9], [0.0, -0.4, 0.1, 0.6]]
# [0, -3, 0.3]: an order whose segments include one-state-per-block ones
# in multi-state subsets (the case of the regression test)
PTS3 = [[0.0, -3.0, 0.3], [0.0, 1.1, 0.5]]
# the values of the release before the compiled programs (einsum firings,
# one permutation at a time), use_cache=False
CUBIC_K4 = [0.005032753283995273, 0.0055337359425641774]
OSC_K3 = [0.023570165330422558, -0.09602945318852736]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(SS.ENGINE_ENV, raising=False)
    monkeypatch.delenv(SS.FALLBACK_ENV, raising=False)
    SS._clear_caches()
    yield
    SS._clear_caches()


def cubic():
    """One field, ``-mu x - eps x^3 + h``: every edge a scalar entry."""
    return (SDE('ss_compiled_cubic').parameter('mu', default=1.0)
            .parameter('eps', default=0.05).parameter('h', default=0.3)
            .parameter('D', default=1.0, domain='positive').field('x')
            .drift('x', '-mu*x - eps*x^3 + h')
            .noise('xi', Gaussian(var='2*D'), into={'x': 1}).build())


def oscillator():
    """Three fields (an oscillator driven by red noise): multi-state
    entries, so subsets that must not take the flat-array path."""
    spec = importlib.util.spec_from_file_location(
        'ss_models_compiled', os.path.join(HERE, 'test_statespace_integrator.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.oscillator_red_noise()


def _run(model, k, ext, pts):
    return compute_cumulants(model, k=k, max_ell=1, external_fields=ext,
                             tau_grid=np.array([0.0]), points=np.array(pts),
                             use_cache=False, parallel=False, verbose=False)


def _vals(res, pts):
    return [complex(res['total_C'](*p)) for p in pts]


def _serial():
    """A subset serial: the subsets built after this call have larger ones."""
    return next(SS._SUBSET_SERIAL)


def _subsets(since):
    """The live subsets built after ``_serial()`` returned ``since``."""
    gc.collect()
    return [o for o in gc.get_objects()
            if isinstance(o, SS.SubsetSS) and o.serial > since]


def _count_calls(monkeypatch, name):
    calls = [0]
    orig = getattr(SS.SubsetSS, name)

    def spy(self, *a, **kw):
        calls[0] += 1
        return orig(self, *a, **kw)
    monkeypatch.setattr(SS.SubsetSS, name, spy)
    return calls


def test_permutation_batches_match_one_by_one_and_the_einsum_path(
        monkeypatch):
    calls = _count_calls(monkeypatch, 'evaluate_perms')
    res = _run(cubic(), 4, [('dx', 1)] * 4, PTS4)
    on = _vals(res, PTS4)
    assert calls[0] > 0                         # the batches were taken
    monkeypatch.setattr(SS, 'PERM_BATCH_MIN', 0)
    SS.release_programs()
    n_on = calls[0]
    off = _vals(res, PTS4)
    assert calls[0] == n_on                     # one permutation at a time
    for a, b in zip(on, off):
        assert abs(a - b) <= 1e-13 * abs(b)
    # the flat arrays against the einsum firings: subsets built as if an
    # edge had several states (``_Fire`` events, Kronecker-sum segments,
    # the dict-based run) give the flat path's values to the bit
    orig = SS.SubsetSS.__init__

    def einsum_only(self, *a, **kw):
        orig(self, *a, **kw)
        self.scalar = False
    monkeypatch.setattr(SS.SubsetSS, '__init__', einsum_only)
    ref = _vals(_run(cubic(), 4, [('dx', 1)] * 4, PTS4), PTS4)
    assert off == ref
    for v, pin in zip(off, CUBIC_K4):
        assert v.imag == 0 and abs(v.real - pin) <= 1e-12 * abs(pin)


def test_program_cache_cap_and_release(monkeypatch):
    t0 = _serial()
    res = _run(cubic(), 4, [('dx', 1)] * 4, PTS4)
    first = _vals(res, PTS4)
    assert SS.program_cache_bytes() > 0
    assert first == _vals(res, PTS4)            # served from the cache
    SS.release_programs()
    assert SS.program_cache_bytes() == 0
    assert all(s._pc is None for s in _subsets(t0))
    # a cap every subset is over: each drops its programs after use
    monkeypatch.setattr(SS, 'PROGRAM_CACHE_BYTES', 1)
    tiny = _vals(res, PTS4)
    assert SS.program_cache_bytes() == 0
    assert all(s._pc is None for s in _subsets(t0))
    assert tiny == first == _vals(res, PTS4)


def test_multi_state_subsets_keep_the_einsum_path():
    """Regression: a segment of a multi-state subset whose blocks happen to
    have one state each took the flat-array path, which only scalar
    subsets have the per-edge numbers for (a TypeError)."""
    t0 = _serial()
    res = _run(oscillator(), 3, [('p', 1), ('q', 1), ('z', 1)], PTS3)
    vals = _vals(res, PTS3)
    subs = _subsets(t0)
    assert any(not s.scalar for s in subs)
    flat_blocks = 0
    for s in subs:
        assert s.scalar == all(e.n == 1 for e in s.edge_ops)
        if s.scalar or s._pc is None:
            continue
        for seg in s._pc.segs.values():
            assert not seg.scalar
            flat_blocks += seg.D == len(seg.blocks)
    assert flat_blocks > 0                      # the case the bug hit
    for v, pin in zip(vals, OSC_K3):
        assert v.imag == 0 and abs(v.real - pin) <= 1e-12 * abs(pin)


def test_prepass_charges_the_programs():
    res = _run(cubic(), 4, [('dx', 1)] * 4, PTS4)
    est = res['phase_j_memory']
    assert est['ss_program_bytes'] > 0 and est['ss_program_max_bytes'] > 0
    assert est['ss_program_bytes'] <= (SS.PROGRAM_CACHE_BYTES
                                       + est['ss_program_max_bytes'])
    assert est['bytes'] >= est['ss_program_bytes']
    # k <= 2: at most three orders per subset, not charged
    est2 = compute_cumulants(cubic(), k=2, max_ell=1,
                             external_fields=[('dx', 1)] * 2,
                             tau_grid=np.array([0.0, 0.5]), use_cache=False,
                             parallel=False, verbose=False)['phase_j_memory']
    assert est2.get('ss_program_bytes', 0) == 0


def test_prepass_program_charge_is_the_sum_up_to_the_cap(monkeypatch):
    """Under the cap the charge is the sum; over it, the cap plus the
    largest diagram's (compiled over the cap before it is dropped)."""
    calls = [0]

    def fake(*a, **kw):
        calls[0] += 1
        return (0, 0, 1000)
    monkeypatch.setattr(SS, 'diagram_estimate', fake)
    pts = [[0.0, 0.3, 0.6]]
    est = _run(cubic(), 3, [('dx', 1)] * 3, pts)['phase_j_memory']
    n = calls[0]
    assert n >= 3
    assert est['ss_program_bytes'] == 1000 * n
    assert est['ss_program_max_bytes'] == 1000
    monkeypatch.setattr(SS, 'PROGRAM_CACHE_BYTES', 1500)
    est = _run(cubic(), 3, [('dx', 1)] * 3, pts)['phase_j_memory']
    assert est['ss_program_bytes'] == 1500 + 1000


def test_freed_subsets_settle_without_taking_the_cache_lock():
    """Regression: a subset freed by the cyclic GC settled its program
    bytes from a weakref callback that took ``_PROG_LOCK``; a collection
    that starts while the lock is held (any allocation under it) hung."""
    pts = [[0.0, 0.3, 0.6]]
    res = _run(cubic(), 3, [('dx', 1)] * 3, pts)
    _vals(res, pts)
    assert SS.program_cache_bytes() > 0
    res['_cycle'] = res                 # its subsets: freed by the GC only
    del res
    done = threading.Event()

    def collect():
        with SS._PROG_LOCK:
            gc.collect()
        done.set()
    threading.Thread(target=collect, daemon=True).start()
    assert done.wait(30), 'gc under _PROG_LOCK did not return'
    assert SS.program_cache_bytes() == 0
