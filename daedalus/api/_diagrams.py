"""
Diagram-stage enumeration with disk caching.

Wraps the four-stage diagram pipeline:
    prediagram_cache.load_prediagrams → enumerate_all_typed
                                      → filter_causal
                                      → deduplicate_typed_diagrams

into a single ``enumerate_unique_diagrams(...)`` call that caches the
final ``unique`` list per ``(model_tag, taylor_order, k, ell, ext_fields)``
as a sibling ``.sobj`` file under ``saved_models/<model>/``, alongside
the Taylor-expansion artefact ``saved_models/<model>/expand_taylor<N>.sobj``.

The cache slot lives in the same directory as the propagator cache
written by ``daedalus.api._propagator``, so a single ``saved_models/<model>``
directory holds all symbolic+combinatorial state for a model.

Cache invalidation
------------------
- Filename embeds ``k``, ``ell`` and a stable tag of ``external_fields``.
- Model field-list edits should bump ``model['name']`` (or remove the
  whole cache dir).  External-field permutations get distinct cache
  files automatically via the tag.
"""
from __future__ import annotations

import re

from daedalus.api._propagator import cache_signature_stale, model_cache_signature
from daedalus.engine.core.cache import PipelineCache
from daedalus.engine.core.vertices import ConvVertexType
from daedalus.engine.diagrams.causality import filter_causal
from daedalus.engine.diagrams.symmetry import deduplicate_with_multiplicities
from daedalus.engine.diagrams.type_assignment import enumerate_all as enumerate_all_typed
from daedalus.engine.enumeration import prediagram_cache as pd_format


def _ext_fields_tag(external_fields):
    """Stable filename-safe tag for a list of (str, int) external-field tuples."""
    return '_'.join(f'{name}{idx}' for name, idx in external_fields)


#: Root for the MODEL-INDEPENDENT prediagram cache.
#:
#: The prediagram set depends on ``(k, ell)`` ALONE -- not on the
#: model, its external fields, or its taylor order.  Caching it under
#: ``saved_models/<model>/`` (where the typed-diagram cache lives) would
#: therefore recompute it once per model, once per external-field choice and
#: once per taylor order, which at (k=2, ell=2) costs ~76 s every time.  This
#: root is deliberately a sibling of ``cache_dir_root`` so a single copy is
#: shared by every model.
PREDIAGRAM_CACHE_ROOT = 'saved_prediagrams'

#: Format selection, lookup order and the file layout all live in
#: :mod:`daedalus.engine.enumeration.prediagram_cache`.  In short: a local v2 file
#: (packed certs -- ~4-5x smaller on disk, ~350x smaller live) is preferred,
#: a local v1 file (pickled Sage records, written by older runs) is still
#: read but never written, the cells shipped with the package
#: (``daedalus/engine/enumeration/shipped_prediagrams/``, k <= 4 and ell <= 2 plus a few
#: more) are read next, and only a miss on all three computes via the
#: streaming path and writes a local v2 file.  Nothing under this root is
#: tracked in git.


def _model_cache_dir(model, taylor_order, cache_dir_root):
    """Cache directory for a model's cross-call artefacts.

    Per-model (NOT per-taylor-order): the propagator and any other
    taylor-order-independent assets live here.  Artefacts that DO
    depend on taylor_order (the diagram set, the expand result) carry
    that dependence in their filenames instead (``_taylor<N>`` suffix).
    """
    prop_tag = re.sub(r'[^A-Za-z0-9]+', '_', model['name']).strip('_').lower()
    return f'{cache_dir_root}/{prop_tag}'


def excluded_types_digest(types, entries=(), resp_idx=None, phys_idx=None):
    """12 hex digits of the sorted text signatures of ``types``
    (``final_integral.type_signature``) and of the propagator ``entries``
    ``(phys, resp)`` (by their field names when the index maps are given):
    the cache-name key of a typing that leaves those out.  Stable across
    processes and list orders."""
    import hashlib
    from daedalus.engine.integration.time_domain.final_integral import (
        type_signature)
    phys_name = {v: k for k, v in (phys_idx or {}).items()}
    resp_name = {v: k for k, v in (resp_idx or {}).items()}
    lines = [type_signature(t) for t in types]
    lines += [f'G[{phys_name.get(p, p)!r},{resp_name.get(r, r)!r}]'
              for p, r in entries]
    text = '\n'.join(sorted(lines))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def enumeration_procs(parallel, n_workers):
    """Worker processes of a streamed prediagram enumeration (a cache miss of
    an unshipped cell): ``n_workers`` when ``parallel`` and it was given,
    else 1 -- a streamed cell is usually small, so the pool is not started
    unasked.  ``DAEDALUS_PREDIAGRAM_PROCS`` still overrides (scripts); macOS
    never forks, so there it is serial."""
    if not parallel or n_workers is None:
        return 1
    return max(1, int(n_workers))


def enumerate_unique_diagrams(
    ft,
    model: dict,
    *,
    k: int,
    max_ell: int,
    external_fields,
    G_ft,
    resp_idx,
    phys_idx,
    vtypes,
    stypes,
    cache_dir_root: str = 'saved_models',
    prediagram_cache_root: str | None = None,
    use_cache: bool = True,
    stream_prediagrams: bool = False,
    parallel: bool = False,
    n_workers: int | None = None,
    verbose: bool = True,
    exclude_types=(),
    exclude_entries=(),
):
    """
    Enumerate deduplicated typed causal diagrams for ``ell = 0 ... max_ell``.

    Parameters
    ----------
    ft : FieldTheory
        Already-expanded field theory (must satisfy ``ft.taylor_order``).
    model : dict
        Model spec, must contain ``model['name']`` for the cache key.
    k, max_ell : int
        External-leg count and max loop order.
    external_fields : list of (str, int)
        Length-k list of leaf field tuples.  Encoded in the cache key.
    G_ft : Sage matrix
        Symbolic propagator (rows=phys, cols=resp).  Used by typing
        only — its parameter values don't matter to the diagram set,
        only its zero/nonzero pattern.
    resp_idx, phys_idx : dict
        Field-index maps from ``build_field_index_map``.
    vtypes, stypes : lists
        Vertex/source type lists from ``extract_*_types``.
    cache_dir_root : str
    prediagram_cache_root : str or None
        Root for the shared, model-independent prediagram cache.
        Keyed by ``(k, ell)`` only, so one copy serves every model.
        ``None`` resolves to :data:`PREDIAGRAM_CACHE_ROOT` at call time
        (rather than at import time, so the module constant stays
        overridable).
    use_cache : bool
        If False, always recompute and never write.  The prediagrams then
        come from ``prediagram_cache.load_prediagrams(use_cache=False,
        stream=stream_prediagrams)``.
    stream_prediagrams : bool, default False
        Only with ``use_cache=False``.  True: the in-memory streaming
        enumerator (source ``'streamed'``; the spatial path asks for it);
        False: the eager enumerator's records (source ``'eager'``,
        what this path always returned before; the temporal compute path
        passes ``prediagram_cache.TEMPORAL_CACHE_OFF_STREAMS``, which is
        False).  ``DAEDALUS_PREDIAGRAM_EAGER`` overrides it.  The two
        sources hold other labelled representatives of the same classes in
        another order: nothing downstream may pick a diagram by its position
        in the returned lists.
    parallel : bool, default False
        If True, fan the per-prediagram type-assignment stage across a
        fork-based ``multiprocessing.Pool`` (see
        ``daedalus.engine.diagrams.type_assignment.enumerate_all``).  Skipped on
        cache hits; serial on macOS, which never forks.
    n_workers : int or None, default None
        Worker count when ``parallel=True``.  ``None`` lets the
        underlying enumerator pick
        ``min(os.cpu_count(), len(prediagrams))``.  Given, it is also the
        process count of a streamed prediagram enumeration (a cache miss;
        :func:`enumeration_procs`).
    verbose : bool
    exclude_types : sequence of vertex / source types, default ()
        Types (members of ``vtypes`` / ``stypes``, by identity) the typing
        never assigns: the diagrams returned are exactly those of the full
        enumeration that use none of them, in the same order, with the same
        class representatives and multiplicities (a typed diagram is one
        type per vertex, the type assignment walks each candidate list in
        order, and isomorphic diagrams use the same types).  The compute
        path passes the types that are structurally 0 at the run's values
        (``final_integral.zero_vertex_types``).  Such a run has its own
        cache file (the stage name ends in ``_zx`` and a digest of the
        excluded types' signatures, ``final_integral.type_signature``); an
        empty list keeps the name of the full enumeration.
    exclude_entries : sequence of (phys, resp), default ()
        Propagator entries no edge is typed with (on top of the literal
        zeros of ``G_ft``): the diagrams with such an edge are left out the
        same way.  The compute path passes the entries that are exactly 0
        at the run's values (``final_integral.zero_propagator_entries``);
        they join the ``_zx`` digest, by field name.

    Returns
    -------
    unique_by_ell : dict[int, list[TypedDiagram]]
    multiplicity_by_ell : dict[int, list[int]]
        Parallel to ``unique_by_ell``: ``multiplicity_by_ell[ell][i]``
        is the dedup-equivalence-class size for ``unique_by_ell[ell][i]``,
        needed to recover the correct 𝒮(Γ) when the per-vertex
        combinatorial formula misses physical-leg permutations at
        sink vertices (see ``deduplicate_with_multiplicities``).
    all_unique    : list[TypedDiagram]
        Concatenation of ``unique_by_ell.values()`` in ell order.
    """
    cache_dir = _model_cache_dir(model, ft.taylor_order, cache_dir_root)
    cache = PipelineCache(cache_dir)
    # Shared across models: prediagrams depend only on (k, ell).
    if prediagram_cache_root is None:
        prediagram_cache_root = PREDIAGRAM_CACHE_ROOT

    ext_tag = _ext_fields_tag(external_fields)
    # Bumped from ``unique_typed_*`` to invalidate caches written before
    # the multiplicity-aware dedup landed; old caches lack the
    # multiplicity field and would silently zero the bug-fix.
    #
    # The taylor_order suffix is now in the stage name (rather than the
    # directory) because the diagram set DOES depend on which vertices
    # got included — higher taylor_order brings in higher-degree
    # interaction vertices, which can produce additional valid
    # diagrams at the same (k, ell).  Sibling files for different
    # taylor orders coexist in the same model's cache dir.
    # Cache version bumped 2026-05-26 (v1 → v2): the
    # ``extract_source_types`` upgrade that promotes cross-cumulant /
    # auto-cumulant source monomials to :class:`NoiseSourceType` (so
    # the Phase J non-local kernel substitution actually fires) was
    # not in scope when v1 caches were written.  Old v1 caches encode
    # plain :class:`SourceType` for what should be ``NoiseSourceType``,
    # which silently drops the noise-kernel substitution and
    # collapses every colored-noise diagram to the white-limit
    # answer.  Bumping the version sidesteps the per-leg integrity
    # check we'd otherwise need.
    # Cache version bumped 2026-06-10 (v2 → v3): ``diagram_signature``
    # became a complete isomorphism invariant (canonical form of the
    # coloured incidence digraph).  v2 caches were deduplicated with
    # the old incomplete signature, which COLLIDED non-isomorphic
    # diagram classes at k>=3 (e.g. 4 of the 11 a^3-sector 1-loop
    # classes at k=3 for OU+ax^2+bx^3), silently dropping their
    # integrals.  Loading a v2 cache would resurrect that bug.
    # Cache version bumped 2026-10-24 (v3 → v4): v3 files pickled the
    # prediagram records as plain Sage graphs, and a Sage graph comes back
    # from a pickle with every group of parallel edges in REVERSED iteration
    # order, so a warm run summed the same diagrams in another order than the
    # cold run that wrote the file (totals moved in the last bits).  v4 files
    # hold ``PrediagramRecord``s, which pickle their construction inputs and
    # come back bit for bit (``daedalus.engine.enumeration.prediagram_cache``).
    stage_name = f'unique_typed_mult_v4_{ext_tag}_taylor{ft.taylor_order}'
    # Conductance vertices: before it a warm expand cache built
    # plain vertices for them and the typed-diagram cache stored those, so
    # a file under the plain name is not trusted for a model whose vertex
    # list has a ``ConvVertexType``.  Every other model keeps its name.
    if any(isinstance(vt, ConvVertexType) for vt in vtypes):
        stage_name += '_convleg'
    if exclude_types or exclude_entries:
        stage_name += '_zx' + excluded_types_digest(
            exclude_types, exclude_entries, resp_idx, phys_idx)
        _out = {id(t) for t in exclude_types}
        vtypes = [t for t in vtypes if id(t) not in _out]
        stypes = [t for t in stypes if id(t) not in _out]

    unique_by_ell: dict[int, list] = {}
    multiplicity_by_ell: dict[int, list] = {}
    all_unique: list = []

    for ell in range(max_ell + 1):
        # ── Cache lookup ──────────────────────────────────────────
        if use_cache and cache.exists(stage_name, k=k, loop_order=ell):
            try:
                cached = cache.load(stage_name, k=k, loop_order=ell)
                # another model text or population size under the same
                # name (or a file without a signature): rebuild
                stale = cache_signature_stale(
                    model, cached.get('cache_signature'))
                if stale is not None:
                    raise ValueError(f'typed-diagram cache {stale}')
                unique = cached['unique']
                multiplicities = cached['multiplicities']
                if verbose:
                    print(f'      ell={ell}: loaded {len(unique)} unique '
                          f'diagrams from cache')
                unique_by_ell[ell] = unique
                multiplicity_by_ell[ell] = multiplicities
                all_unique.extend(unique)
                continue
            except Exception as e:
                if verbose:
                    print(f'      ell={ell}: cache load failed ({e!r}); '
                          f'rebuilding.')

        # ── Build the four stages ────────────────────────────────
        prediagrams, _pd_source = pd_format.load_prediagrams(
            prediagram_cache_root, k, ell,
            use_cache=use_cache, verbose=False, stream=stream_prediagrams,
            n_procs=enumeration_procs(parallel, n_workers),
        )
        if verbose:
            _how = {'computed': f'computed and written to '
                                f'{prediagram_cache_root} as v2',
                    'shipped': 'loaded from the files shipped with the package',
                    'streamed': 'enumerated in memory (cache bypassed)',
                    'eager': 'enumerated eagerly (cache bypassed)'}.get(
                _pd_source, f'loaded from {_pd_source} in '
                            f'{prediagram_cache_root}')
            print(f'      ell={ell}: {len(prediagrams)} prediagrams {_how}')
        typed = enumerate_all_typed(
            prediagrams, external_fields, vtypes, stypes,
            G_ft=G_ft,
            resp_index=resp_idx, phys_index=phys_idx,
            parallel=parallel, n_workers=n_workers,
            zero_entries=exclude_entries,
        )
        causal, n_disc, _ = filter_causal(typed)
        unique, multiplicities = deduplicate_with_multiplicities(causal)

        if verbose:
            print(f'      ell={ell}: {len(prediagrams)} prediag → '
                  f'{len(typed)} typed → {len(causal)} causal → '
                  f'{len(unique)} unique')

        # ── Cache write ──────────────────────────────────────────
        if use_cache:
            try:
                cache.save(stage_name,
                           {'unique': unique,
                            'multiplicities': multiplicities,
                            'spec_signature': model.get('spec_signature'),
                            'cache_signature': model_cache_signature(model)},
                           k=k, loop_order=ell)
                if verbose:
                    print(f'             cached to '
                          f'{cache_dir}/{stage_name}_k{k}_l{ell}.sobj')
            except Exception as e:
                if verbose:
                    print(f'             cache save failed ({e!r}).')

        unique_by_ell[ell] = unique
        multiplicity_by_ell[ell] = multiplicities
        all_unique.extend(unique)

    return unique_by_ell, multiplicity_by_ell, all_unique
