r"""
Field-axis evaluation of multi-field prediagrams (stage 1, standalone)
=====================================================================

Evaluates the stationary connected cumulant of a multi-field model WITHOUT
enumerating field typings.  The typed pipeline (``compute_cumulants``)
expands every prediagram into all of its typed diagrams -- a field pair on
every edge, a vertex type on every vertex -- and integrates each one; on a
model whose saddle is nonzero in every component nothing is pruned and the
count grows like ``N^(half-edges)``.  Here every untyped prediagram is
integrated ONCE: each edge carries the whole propagator matrix through the
model's realization ``G(t) = C e^{At} B`` and each vertex the sum over all
vertex types of its bidegree.  This module is opt-in and does not change the
typed path; nothing in the package calls it.

The identity
------------
Let ``S_int = sum_t c_t ñ^{R_t} φ^{P_t}`` (``c_t`` the literal coefficient of
a vertex / source type ``t``, ``R_t``, ``P_t`` its response / physical leg
multisets, ``n_{t,l}`` the multiplicity of leg ``l``).  The summed vertex
tensor of bidegree ``(a, b)`` (``a`` response legs = out-edges, ``b``
physical legs = in-edges) is symmetric in its ``r`` and in its ``p`` slots:

    V[r_1..r_a; p_1..p_b] = sum over the types t with leg multisets
                            ({r}, {p}) of  (-c_t) prod_l n_{t,l}!

(``-c_t`` from ``Z = ∫ e^{-S}``).  For a prediagram ``P`` (leaves
interchangeable) let ``Aut(P)`` be the automorphism group of its incidence
digraph (one node per vertex and per edge; colour classes: internal
vertices, leaves, edges; leaves free).  Then the sum over the typed classes
of ``P`` of their contributions (Path A factor ``prod n! / |Aut_fix|``, the
field-only dedup, the external mapping sum divided by
``|Aut_free| / |Aut_fix|``) equals

    1/|Aut(P)|  sum_{π: leaves -> positions}  sum_α  prod_v V_v(α) · I_P(α, π)

with ``α`` a field on every half-edge (the leaf half-edges carry the field
of their position) and ``I_P`` the time integral of the propagator
entries.  Proof: two orbit-stabiliser steps -- ``Aut(P)`` acting on the
labellings ``π`` (stabiliser ``Aut_fix(P)``), then ``Aut_fix(P)`` acting on
the pairs (half-edge fields, type choice) whose orbits are the pinned typed
classes and whose stabilisers are the groups ``combinatorial_factor``
computes.

The sweep
---------
The sum over ``α`` is a tensor network (edge kernels ``G(Δt_e)``, vertex
tensors ``V_v``), and the state-space downset sweep of ``statespace.py``
contracts it along the time order.  Absorbing ``C`` into the head vertex and
``B`` into the tail vertex gives the compressed vertex map

    W_v[j_1..j_a; i_1..i_b] = sum V[r; p] prod B[j_s, r_s] prod C[p_s, i_s],

so every edge carries the realization state (dimension ``n_G``, never
``n_G x N_fields``) and the firing map of vertex ``v`` contracts its in-edge
axes and opens its out-edge axes jointly through ``W_v``.  Everything else
is the sweep of ``statespace.py``: stationary states
``X_J = -(⊕_{act} A)^{-1} sum_v F_v X_{J\v}`` before the first external
time, contraction of the edges into a leaf with ``C[f_leaf, :]`` at its
time, ``X <- exp(G L) X`` between external times (``G`` block lower
triangular over the downsets), and ``X_V`` after the last external time.

Numerics: the realization is brought to complex Schur form ``A = Q T Q^*``
once per model (unitary; defective or complex spectra need nothing
special).  A stationary solve with the same upper-triangular ``T`` on every
axis is exact back-substitution, run here as the finite Neumann series of
its strictly upper part (nilpotent, ``p(n-1)+1`` vectorised steps).  The
segment generator is a sparse matrix (Kronecker sums of ``T`` and the
firing maps), propagated by ``scipy.sparse.linalg.expm_multiply``.

Scope (stage 1)
---------------
Stationary (``t_min = -inf``) cumulants of physical external fields;
white sources with numeric coefficients; no time-dependent parameters,
conductance kernels, delay kernels, non-local cumulant sources or ``Conv``
vertices; a realization with no δ part (``D = 0``) that is Hurwitz.
Anything else raises :class:`FieldAxisUnsupported` (use
``compute_cumulants``).  Prediagrams whose every field assignment carries a
structurally zero vertex tensor or propagator entry are skipped exactly
(0/1 support contraction), so they add exact zeros as on the typed path.
"""

from __future__ import annotations

import string
import time
from collections import Counter, defaultdict
from itertools import permutations
from math import factorial

import numpy as np
import scipy.linalg as _sla
import scipy.sparse as _sp
from scipy.sparse.linalg import expm_multiply as _expm_multiply

from daedalus.engine.errors import DaedalusError

__all__ = ['FieldAxisUnsupported', 'FieldAxisModel', 'prepare_model',
           'prediagram_aut_order', 'field_axis_cumulants']


class FieldAxisUnsupported(DaedalusError, ValueError):
    """The model or request is outside the field-axis evaluator's scope;
    ``reason`` is a short machine-readable tag."""

    def __init__(self, reason, detail=''):
        self.reason = reason
        super().__init__(f'field axis: {reason}' + (f' ({detail})'
                                                     if detail else ''))


# ─── the model ────────────────────────────────────────────────────────────

class FieldAxisModel:
    """What the sweep needs, at one parameter point: the Schur-form
    realization ``(T, Bt = Q^* B, Ct = C Q)``, the field index maps, the
    summed vertex tensors ``V[(a, b)]`` (response slots first) and their
    compressed maps ``W[(a, b)]`` (out slots first, shape ``(n,)*(a+b)``),
    and the 0/1 supports used to skip exactly-zero prediagrams."""

    def __init__(self, A, B, C, resp_index, phys_index, types, num_values,
                 entry_states, is_real):
        self.resp_index = dict(resp_index)
        self.phys_index = dict(phys_index)
        self.is_real = bool(is_real)
        A = np.asarray(A, dtype=complex)
        T, Q = _sla.schur(A, output='complex')
        self.n = T.shape[0]
        self.T = T
        self.Td = np.diag(T).copy()
        self.Tu = np.triu(T, 1)
        self.Bt = Q.conj().T @ np.asarray(B, dtype=complex)
        self.Ct = np.asarray(C, dtype=complex) @ Q
        nR = len(self.resp_index)
        nP = len(self.phys_index)
        self.V = {}
        for t in types:
            pl = list(getattr(t, 'physical_legs', None) or [])
            rl = list(t.response_legs)
            a, b = len(rl), len(pl)
            w = -complex(num_values(t.coefficient))
            if w == 0:
                continue
            for c in list(Counter(rl).values()) + list(Counter(pl).values()):
                w *= factorial(c)
            V = self.V.setdefault((a, b), np.zeros((nR,) * a + (nP,) * b,
                                                   dtype=complex))
            ri = [self.resp_index[x] for x in rl]
            pi = [self.phys_index[x] for x in pl]
            for rp in set(permutations(ri)):
                for pp in set(permutations(pi)):
                    V[rp + pp] += w
        self.V = {k: v for k, v in self.V.items() if np.any(v != 0)}
        self.V_support = {k: (v != 0).astype(float) for k, v in self.V.items()}
        # G[p, r] structurally zero <=> its minimal entry realization is empty
        self.G_support = (np.asarray(entry_states) > 0).astype(float).T
        self.W = {k: self._compress(v, k) for k, v in self.V.items()}
        self._mats = {}

    def _compress(self, V, ab):
        a, b = ab
        W = V
        # contract each response slot r with Bt[j, r] (new slot j at the
        # end), then each physical slot p with Ct[p, i]; slot order kept
        for _ in range(a):
            W = np.tensordot(W, self.Bt, axes=([0], [1]))
        for _ in range(b):
            W = np.tensordot(W, self.Ct, axes=([0], [0]))
        return np.ascontiguousarray(W)

    def wmat(self, ab):
        """``W[(a, b)]`` as an ``n^a x n^b`` sparse-ready matrix."""
        a, b = ab
        return self.W[ab].reshape(self.n ** a, self.n ** b)

    def ksum(self, p):
        """Sparse ``⊕_{p axes} T`` (C order), cached."""
        key = ('ksum', p)
        hit = self._mats.get(key)
        if hit is None:
            n = self.n
            if p == 0:
                hit = _sp.csr_matrix((1, 1), dtype=complex)
            else:
                Ts = _sp.csr_matrix(self.T)
                hit = None
                for ax in range(p):
                    term = _sp.kron(_sp.kron(_sp.identity(n ** ax),
                                             Ts), _sp.identity(
                                                 n ** (p - ax - 1)))
                    hit = term if hit is None else hit + term
                hit = hit.tocsr()
            self._mats[key] = hit
        return hit

    def ksum_solve(self, R):
        """``Y`` with ``(⊕_{axes of R} T) Y = R``: back-substitution on the
        upper-triangular Kronecker sum, as the finite Neumann series of its
        strictly upper part (exact after ``p(n-1)+1`` steps)."""
        p = R.ndim
        if p == 0:
            raise ValueError('a stationary state with no active edge')
        n = self.n
        d = np.zeros((n,) * p, dtype=complex)
        for ax in range(p):
            shape = [1] * p
            shape[ax] = n
            d = d + self.Td.reshape(shape)
        Y = R / d
        if n == 1:
            return Y
        for _ in range(p * (n - 1)):
            NY = np.zeros_like(Y)
            for ax in range(p):
                NY += np.moveaxis(np.tensordot(self.Tu, Y, axes=([1], [ax])),
                                  0, ax)
            Y_new = (R - NY) / d
            if np.array_equal(Y_new, Y):
                break
            Y = Y_new
        return Y


def _num_value_fn(num_params):
    from sage.all import SR
    subs = dict(num_params or {})

    def val(expr):
        v = SR(expr).subs(subs)
        try:
            return complex(v)
        except TypeError as exc:
            raise FieldAxisUnsupported(
                'symbolic_coefficient',
                f'{expr} is not numeric at the parameter values') from exc
    return val


def prepare_model(model, k, external_fields, *, parameters=None,
                  use_cache=True, taylor_order=None, verbose=False):
    """The model's stages [1]-[4] at the parameter point (expansion,
    propagator, mean field, poles), taken from a ``compute_cumulants`` call
    at ``max_ell=0`` inside ``stage_memo()`` -- so the field axis sees
    exactly the vertex types, saddle and propagator the typed path uses --
    and the field-axis model built from them.  Returns
    ``(FieldAxisModel, info)``; ``info['tree']`` is that call's result."""
    from daedalus.api.compute import compute_cumulants, stage_memo
    from daedalus.engine.diagrams.type_assignment import build_field_index_map
    from daedalus.engine.core.vertices import ConvVertexType, NoiseSourceType
    from daedalus.engine.integration.time_domain import statespace as _ss

    if model.get('time_dependent_parameters'):
        raise FieldAxisUnsupported('time_dependent_parameters')
    if model.get('kernel_ft_image') is not None:
        raise FieldAxisUnsupported('kernel_terms',
                                   'conductance / delay kernels')
    kw = {}
    if parameters is not None:
        kw['parameters'] = parameters
    if taylor_order is not None:
        kw['taylor_order'] = taylor_order
    with stage_memo() as memo:
        tree = compute_cumulants(model, k=k, max_ell=0,
                                 external_fields=list(external_fields),
                                 tau_grid=np.array([0.0]) if k <= 2 else None,
                                 points=None if k <= 2 else [(0.0,) * k],
                                 use_cache=use_cache, parallel=False,
                                 verbose=verbose, **kw)
        entries = list(memo.entries.values())
    if len(entries) != 1:
        raise FieldAxisUnsupported('stages_unavailable',
                                   'compute_cumulants did not store its stages')
    st = entries[0]
    ft, vtypes, stypes, prop, mf = (st['ft'], st['vtypes'], st['stypes'],
                                    st['prop'], st['mf'])
    types = list(vtypes) + list(stypes)
    for t in types:
        if isinstance(t, ConvVertexType):
            raise FieldAxisUnsupported('conv_vertex')
        if isinstance(t, NoiseSourceType):
            raise FieldAxisUnsupported('nonlocal_cumulant_source')
    num_params = mf['num_params']
    ops, why = _ss.realization_for(prop, num_params)
    if ops is None:
        raise FieldAxisUnsupported('no_realization', str(why))
    real = ops.real
    if real.hurwitz is False:
        raise FieldAxisUnsupported('not_hurwitz')
    if real.n_states == 0:
        raise FieldAxisUnsupported('no_dynamics')
    if np.any(np.asarray(real.D) != 0):
        raise FieldAxisUnsupported('delta_part',
                                   'the propagator has a δ(t) part')
    resp_idx, phys_idx = build_field_index_map(
        list(ft._ns._ring_var_names), ft._n_tilde)
    for f in external_fields:
        if f not in phys_idx:
            raise FieldAxisUnsupported('response_external', str(f))
    # the realization's column / row order is the index maps' order: check
    # it on one transfer value per entry (cheap; a mismatch would mean a
    # silently permuted propagator)
    s0 = 1.37 + 0.21j
    Gs = real.transfer(s0)
    for (p, r), ent in real.entries.items():
        if ent.n_states == 0:
            continue
        ref = complex(ent.transfer(s0))
        if abs(Gs[p, r] - ref) > 1e-8 * max(1.0, abs(ref)):
            raise FieldAxisUnsupported(
                'realization_order', f'G[{p},{r}] {Gs[p, r]} vs {ref}')
    fam = FieldAxisModel(real.A, real.B, real.C, resp_idx, phys_idx, types,
                         _num_value_fn(num_params), real.entry_states,
                         is_real=not np.iscomplexobj(real.A))
    info = dict(tree=tree, num_params=num_params, n_states=real.n_states,
                truncation=getattr(real, 'truncation', None))
    return fam, info


# ─── one prediagram ───────────────────────────────────────────────────────

def prediagram_aut_order(D, leaves):
    """``|Aut(P)|``: automorphisms of the incidence digraph (a node per
    vertex and per edge, ``u -> e -> w``) with colour classes internal
    vertices / leaves / edges; leaves free."""
    from sage.all import DiGraph
    leafset = set(leaves)
    G = DiGraph(multiedges=False, loops=False)
    cls = defaultdict(list)
    for v in D.vertices():
        G.add_vertex(('V', v))
        cls['leaf' if v in leafset else 'int'].append(('V', v))
    for i, (u, w, _lab) in enumerate(D.edges()):
        G.add_vertex(('E', i))
        G.add_edge(('V', u), ('E', i))
        G.add_edge(('E', i), ('V', w))
        cls['edge'].append(('E', i))
    part = [cls[c] for c in ('int', 'leaf', 'edge') if cls[c]]
    return int(G.automorphism_group(partition=part).order())


_LETTERS = string.ascii_letters


class _Prediagram:
    """The geometry of one prediagram: internal vertices ``0..m-1``, edges
    ``(tail, head)`` with ends ``('v', i)`` or ``('l', j)`` (leaf ``j`` of
    the record's leaf list), the downsets, and the sparse operators of the
    sweep, built on first use."""

    def __init__(self, rec, fam):
        D, _G, leaves, _internal = rec
        self.rec = rec
        self.fam = fam
        self.leaves = list(leaves)
        leafpos = {lf: j for j, lf in enumerate(self.leaves)}
        internal = [v for v in D.vertices() if v not in leafpos]
        vid = {v: i for i, v in enumerate(internal)}
        self.m = len(internal)
        self.edges = []
        for (u, w, _lab) in D.edges():
            t = ('l', leafpos[u]) if u in leafpos else ('v', vid[u])
            h = ('l', leafpos[w]) if w in leafpos else ('v', vid[w])
            self.edges.append((t, h))
        self.dag = D.is_directed_acyclic()
        self.out_e = [[] for _ in range(self.m)]
        self.in_e = [[] for _ in range(self.m)]
        self.preds = [set() for _ in range(self.m)]
        self.leaf_tail = {}            # leaf j -> edge into it
        self.leaf_is_tail = False
        for e, (t, h) in enumerate(self.edges):
            if t[0] == 'v':
                self.out_e[t[1]].append(e)
            else:
                self.leaf_is_tail = True
            if h[0] == 'v':
                self.in_e[h[1]].append(e)
                if t[0] == 'v':
                    self.preds[h[1]].add(t[1])
            else:
                self.leaf_tail[h[1]] = e
        self.bideg = [(len(self.out_e[v]), len(self.in_e[v]))
                      for v in range(self.m)]
        self._gen = {}
        self._stat = None

    # ── liveness ──
    def live(self, ext_idx):
        """False when every field assignment of every labelling carries a
        structurally zero vertex tensor or propagator entry (so the
        prediagram is exactly 0), or the prediagram cannot carry the
        request at all (not a DAG, a leaf with an out-edge, a vertex
        bidegree without a type)."""
        if not self.dag or self.leaf_is_tail:
            return False
        if any(bd not in self.fam.V for bd in self.bideg):
            return False
        fam = self.fam
        letters = iter(_LETTERS)
        rl = {e: next(letters) for e in range(len(self.edges))}
        pl = {e: next(letters) for e in range(len(self.edges))}
        ops, subs = [], []
        for v in range(self.m):
            ops.append(fam.V_support[self.bideg[v]])
            subs.append(''.join(rl[e] for e in self.out_e[v])
                        + ''.join(pl[e] for e in self.in_e[v]))
        for e in range(len(self.edges)):
            ops.append(fam.G_support)
            subs.append(rl[e] + pl[e])
        nP = len(fam.phys_index)
        for perm in permutations(range(len(self.leaves))):
            o2, s2 = list(ops), list(subs)
            for j in range(len(self.leaves)):
                vec = np.zeros(nP)
                vec[ext_idx[perm[j]]] = 1.0
                o2.append(vec)
                s2.append(pl[self.leaf_tail[j]])
            if np.einsum(','.join(s2) + '->', *o2, optimize='greedy') != 0:
                return True
        return False

    # ── structure ──
    def act(self, J, passed):
        """Active edges (sorted) of downset ``J`` once the leaves in
        ``passed`` are behind: tail placed, head neither placed nor
        passed."""
        out = []
        for e, (t, h) in enumerate(self.edges):
            if t[0] != 'v' or t[1] not in J:
                continue
            if h[0] == 'v':
                if h[1] in J:
                    continue
            elif h[1] in passed:
                continue
            out.append(e)
        return tuple(out)

    def placeable(self, v, passed):
        # v must precede every leaf it feeds
        return not any(self.edges[e][1][0] == 'l'
                       and self.edges[e][1][1] in passed
                       for e in self.out_e[v])

    def closure(self, starts, passed):
        seen = set(starts)
        front = list(starts)
        while front:
            nxt = []
            for I in front:
                for v in range(self.m):
                    if v in I or not self.preds[v] <= I \
                            or not self.placeable(v, passed):
                        continue
                    J = I | {v}
                    if J not in seen:
                        seen.add(J)
                        nxt.append(J)
            front = nxt
        return sorted(seen, key=lambda I: (len(I), sorted(I)))

    @staticmethod
    def _order_index(axes, order, n):
        """For each flat index of the layout ``order`` (C order), the flat
        index of the same element in the layout ``axes``."""
        p = len(axes)
        if p == 0:
            return np.zeros(1, dtype=np.int64)
        pos = [axes.index(e) for e in order]
        return np.arange(n ** p).reshape((n,) * p).transpose(pos).ravel()

    def fire(self, v, I, J, passed):
        """Sparse firing map ``vec(X_I) -> vec(X_J)`` of vertex ``v``
        (``J = I + v``)."""
        n = self.fam.n
        aI, aJ = self.act(I, passed), self.act(J, passed)
        ins, outs = self.in_e[v], self.out_e[v]
        rest = [e for e in aI if e not in ins]
        W = _sp.csr_matrix(self.fam.wmat(self.bideg[v]))
        F = _sp.kron(W, _sp.identity(n ** len(rest)), format='coo')
        rows = self._order_index(aJ, list(outs) + rest, n)[F.row]
        cols = self._order_index(aI, list(ins) + rest, n)[F.col]
        return _sp.coo_matrix((F.data, (rows, cols)),
                              shape=(n ** len(aJ), n ** len(aI))).tocsr()

    # ── stationary states (shared by every labelling and point) ──
    def stationary(self):
        if self._stat is not None:
            return self._stat
        fam = self.fam
        n = fam.n
        downs = self.closure([frozenset()], frozenset())
        X = {frozenset(): np.ones((), dtype=complex)}
        for J in downs:
            if not J:
                continue
            aJ = self.act(J, frozenset())
            R = None
            for v in sorted(J):
                if any(w in J for w in self._succ(v)):
                    continue                    # not maximal
                I = J - {v}
                if I not in X:
                    continue
                term = self.fire(v, I, J, frozenset()) @ X[I].reshape(-1)
                R = term if R is None else R + term
            if R is None:
                continue
            X[J] = fam.ksum_solve(-R.reshape((n,) * len(aJ)))
        self._stat = X
        return X

    def _succ(self, v):
        return {self.edges[e][1][1] for e in self.out_e[v]
                if self.edges[e][1][0] == 'v'}

    # ── a segment generator (per set of passed leaves) ──
    def generator(self, passed):
        key = frozenset(passed)
        hit = self._gen.get(key)
        if hit is not None:
            return hit
        fam = self.fam
        n = fam.n
        # every downset that can occur after these leaves: closure of all
        # downsets containing the tails of the edges into passed leaves
        need = {self.edges[self.leaf_tail[j]][0][1] for j in key}
        allds = self.closure([frozenset()], frozenset())
        downs = [J for J in allds if need <= J]
        offs, acts, tot = {}, {}, 0
        for J in downs:
            acts[J] = self.act(J, key)
            offs[J] = tot
            tot += n ** len(acts[J])
        blocks = []
        for J in downs:
            p = len(acts[J])
            M = fam.ksum(p).tocoo()
            blocks.append((M.data, M.row + offs[J], M.col + offs[J]))
            for v in sorted(J):
                if any(w in J for w in self._succ(v)):
                    continue
                I = J - {v}
                if I not in offs or not self.placeable(v, key):
                    continue
                F = self.fire(v, I, J, key).tocoo()
                blocks.append((F.data, F.row + offs[J], F.col + offs[I]))
        data = np.concatenate([b[0] for b in blocks]) if blocks else \
            np.zeros(0, complex)
        rows = np.concatenate([b[1] for b in blocks]) if blocks else \
            np.zeros(0, int)
        cols = np.concatenate([b[2] for b in blocks]) if blocks else \
            np.zeros(0, int)
        G = _sp.csc_matrix((data, (rows, cols)), shape=(tot, tot))
        hit = (G, offs, acts)
        self._gen[key] = hit
        return hit

    def _valid(self, J, passed):
        """Every vertex feeding a passed leaf is placed (else the downset
        cannot occur after that leaf's time)."""
        for j in passed:
            if self.edges[self.leaf_tail[j]][0][1] not in J:
                return False
        return True

    # ── one labelling at one point ──
    def sweep(self, leaf_field, leaf_time):
        """``sum_α prod V · I`` for the labelling that puts leaf ``j`` at
        time ``leaf_time[j]`` with physical field index ``leaf_field[j]``."""
        fam = self.fam
        n = fam.n
        times = sorted(set(leaf_time))
        X = dict(self.stationary())
        passed = frozenset()
        prev_t = None
        for ti, t in enumerate(times):
            if prev_t is not None:
                L = t - prev_t
                G, offs, acts = self.generator(passed)
                x = np.zeros(G.shape[0], dtype=complex)
                for J, xJ in X.items():
                    if J in offs:
                        x[offs[J]:offs[J] + n ** len(acts[J])] = xJ.reshape(-1)
                x = _expm_multiply(G * L, x)
                X = {J: x[offs[J]:offs[J] + n ** len(acts[J])].reshape(
                    (n,) * len(acts[J])) for J in offs}
            now = [j for j in range(len(self.leaves)) if leaf_time[j] == t]
            new_passed = passed | frozenset(now)
            Xn = {}
            for J, xJ in X.items():
                if not self._valid(J, new_passed):
                    continue
                axes = list(self.act(J, passed))
                y = xJ
                for j in now:
                    e = self.leaf_tail[j]
                    ax = axes.index(e)
                    y = np.tensordot(fam.Ct[leaf_field[j]], y, axes=([0], [ax]))
                    axes.pop(ax)
                Xn[J] = y
            X = Xn
            passed = new_passed
            prev_t = t
        full = frozenset(range(self.m))
        y = X.get(full)
        if y is None:
            return 0j
        assert y.ndim == 0
        return complex(y)


# ─── the driver ───────────────────────────────────────────────────────────

def _load_prediagrams(k, ell, use_cache):
    from daedalus.api import _diagrams as _dg
    from daedalus.engine.enumeration import prediagram_cache as _pd
    recs, _src = _pd.load_prediagrams(
        _dg.PREDIAGRAM_CACHE_ROOT, k, ell, use_cache=use_cache,
        stream=False)
    return list(recs)


def field_axis_cumulants(model, k, max_ell, external_fields, *,
                         tau_grid=None, points=None, parameters=None,
                         use_cache=True, taylor_order=None, verbose=False,
                         keep_per_prediagram=False):
    """The stationary connected ``k``-point cumulant, loop orders
    ``0..max_ell``, by field-axis evaluation (module docstring).

    ``tau_grid`` (``k = 2``): the cumulant at external times ``(0, τ)``;
    ``points``: a list of ``k``-tuples of external times (any ``k``).
    Returns a dict: ``C_by_ell`` (``{ell: array over the points}``),
    ``C`` (their sum), ``points``, ``stats`` (per ell: prediagrams, live,
    the largest stationary state, downsets, walls) and, with
    ``keep_per_prediagram``, ``per_prediagram`` (per ell, a list of
    ``(record, |Aut(P)|, values)``).
    """
    t_start = time.perf_counter()
    if points is None:
        if tau_grid is None or k != 2:
            raise ValueError('give tau_grid (k = 2) or points')
        points = [(0.0, float(t)) for t in np.atleast_1d(tau_grid)]
    points = [tuple(float(x) for x in p) for p in points]
    if any(len(p) != k for p in points):
        raise ValueError(f'every point needs {k} external times')
    if taylor_order is None:            # compute_cumulants' default
        taylor_order = max(k + 2 * max_ell, 2)
    fam, info = prepare_model(model, k, external_fields,
                              parameters=parameters, use_cache=use_cache,
                              taylor_order=taylor_order, verbose=verbose)
    t_prep = time.perf_counter() - t_start
    ext_idx = [fam.phys_index[f] for f in external_fields]
    C_by_ell = {}
    stats = {}
    per = {}
    for ell in range(max_ell + 1):
        t0 = time.perf_counter()
        recs = _load_prediagrams(k, ell, use_cache)
        vals = np.zeros(len(points), dtype=complex)
        n_live = 0
        max_state = 1
        max_downsets = 0
        kept = []
        for rec in recs:
            P = _Prediagram(rec, fam)
            if len(P.leaves) != k or not P.live(ext_idx):
                continue
            n_live += 1
            D, _G, leaves, _i = rec
            aut = prediagram_aut_order(D, leaves)
            stat = P.stationary()
            max_downsets = max(max_downsets, len(stat))
            max_state = max([max_state] + [x.size for x in stat.values()])
            vP = np.zeros(len(points), dtype=complex)
            for perm in permutations(range(k)):
                fields = [ext_idx[perm[j]] for j in range(k)]
                for ip, pt in enumerate(points):
                    vP[ip] += P.sweep(fields, [pt[perm[j]] for j in range(k)])
            vP /= aut
            vals += vP
            if keep_per_prediagram:
                kept.append((rec, aut, vP))
        C_by_ell[ell] = vals
        stats[ell] = dict(prediagrams=len(recs), live=n_live,
                          max_state=max_state, max_downsets=max_downsets,
                          wall=time.perf_counter() - t0)
        if keep_per_prediagram:
            per[ell] = kept
        if verbose:
            s = stats[ell]
            print(f'      field axis ell={ell}: {s["prediagrams"]} '
                  f'prediagrams, {s["live"]} live, max state '
                  f'{s["max_state"]}, {s["wall"]:.2f}s')
    out = dict(C_by_ell=C_by_ell, C=sum(C_by_ell.values()), points=points,
               stats=stats, n_states=fam.n, prepare_wall=t_prep,
               wall=time.perf_counter() - t_start,
               truncation=info['truncation'])
    if keep_per_prediagram:
        out['per_prediagram'] = per
    return out
