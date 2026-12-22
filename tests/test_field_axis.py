"""Field-axis evaluation (``engine/integration/time_domain/field_axis.py``)
against the typed path (``compute_cumulants``) on small multi-field models.

Each model is evaluated both ways at k=2, ell<=1 (and k=3 at points: tree
level on the complex model, one loop on the defective one).  The field axis integrates every untyped prediagram once, with the
propagator matrix on each edge (realization state) and the summed vertex
tensors on each vertex; the typed path integrates every typed diagram.  The
two must agree per loop order to 1e-12 relative.  The models are chosen so
that the realization is non-symmetric, has complex eigenvalues, is defective
(a Jordan block at the saddle), and has four states with a repeated
eigenvalue (two fields driven by OU-coloured, correlated noise).
"""
import numpy as np
import pytest

from daedalus.api.compute import compute_cumulants
from daedalus.api.noise import Gaussian
from daedalus.api.sde import SDE
from daedalus.engine.integration.time_domain import field_axis as FA

TAUS = np.array([0.0, 0.6, -0.9])
RTOL = 1e-12


def _two_field(name, drift_x, drift_y, params):
    sde = SDE(name)
    for p, v in params.items():
        sde = sde.parameter(p, default=v)
    sde = sde.field('x').field('y')
    sde = sde.drift('x', drift_x).drift('y', drift_y)
    sde = sde.noise('xi', Gaussian(var='2'), into={'x': 1})
    sde = sde.noise('eta', Gaussian(var='2'), into={'y': 1})
    return sde.build()


def model_nonsymmetric():
    """Cubic O(2)-like drift with unequal masses, a one-way-weighted linear
    coupling (A not symmetric, real spectrum) and a drive on both fields:
    the saddle is nonzero in every component, so no typing is pruned."""
    return _two_field(
        'fa_nonsym',
        '-k0*x + a*y - g*x*(x^2 + y^2) + h',
        '-k1*y + b*x - g*y*(x^2 + y^2) + h',
        dict(k0=1.0, k1=1.5, a=0.4, b=0.1, g=0.1, h=0.5))


def model_complex():
    """A rotation: the linearisation has complex eigenvalues."""
    return _two_field(
        'fa_complex',
        '-x - w*y - g*x*(x^2 + y^2) + h',
        '-y + w*x - g*y*(x^2 + y^2) + h',
        dict(w=1.5, g=0.1, h=0.4))


def model_defective():
    """``A = [[-1, 1], [0, -1]]`` at the saddle (y* = 0): a Jordan block."""
    return _two_field(
        'fa_defective',
        '-x + y + g*y^2 + h',
        '-y - c*y^3',
        dict(g=0.3, c=0.2, h=0.5))


def model_coloured():
    """Two driven cubic fields coupled linearly, each driven by an OU noise
    field; the OU fields share a common white noise (correlated colour).
    Four realization states, the OU rate a double eigenvalue."""
    sde = SDE('fa_coloured')
    for p, v in dict(mu=1.0, eps=0.05, J=0.3, h=0.3, r=0.5).items():
        sde = sde.parameter(p, default=v)
    for f in ('x', 'y', 'u', 'v'):
        sde = sde.field(f)
    sde = (sde.drift('x', '-mu*x - eps*x^3 + J*y + u + h')
              .drift('y', '-mu*y - eps*y^3 + J*x + v + h')
              .drift('u', '-r*u').drift('v', '-r*v'))
    sde = sde.noise('xu', Gaussian(var='1'), into={'u': 1})
    sde = sde.noise('xv', Gaussian(var='1'), into={'v': 1})
    sde = sde.noise('xs', Gaussian(var='1'), into={'u': 1, 'v': 1})
    return sde.build()


def _compare(model, ext, max_ell=1, k=2, points=None):
    kw = dict(external_fields=ext, use_cache=False, parallel=False)
    if points is None:
        ref = compute_cumulants(model, k=k, max_ell=max_ell, tau_grid=TAUS,
                                **kw)
        typed = {e: np.asarray(ref['C_tau_by_ell'][e]) for e in
                 range(max_ell + 1)}
        fa = FA.field_axis_cumulants(model, k, max_ell, ext, tau_grid=TAUS,
                                     use_cache=False)
    else:
        ref = compute_cumulants(model, k=k, max_ell=max_ell, points=points,
                                **kw)
        typed = {e: np.array([complex(ref['total_C_by_ell'][e](*p))
                              for p in points]) for e in range(max_ell + 1)}
        fa = FA.field_axis_cumulants(model, k, max_ell, ext, points=points,
                                     use_cache=False)
    for e in range(max_ell + 1):
        a, b = fa['C_by_ell'][e], typed[e]
        scale = np.max(np.abs(b))
        assert scale > 0, f'ell={e}: the typed reference is 0'
        rel = np.max(np.abs(a - b)) / scale
        assert rel <= RTOL, (e, a, b, rel)
    return fa


def test_nonsymmetric_matches_typed():
    fa = _compare(model_nonsymmetric(), [('dx', 1), ('dy', 1)])
    assert fa['stats'][1]['live'] > 0


def test_nonsymmetric_equal_fields_matches_typed():
    # repeated external field: exercises the labelling sum / |Aut(P)|
    _compare(model_nonsymmetric(), [('dx', 1), ('dx', 1)])


def test_complex_eigenvalues_match_typed():
    _compare(model_complex(), [('dx', 1), ('dy', 1)])


def test_defective_linearisation_matches_typed():
    _compare(model_defective(), [('dx', 1), ('dx', 1)])


def test_coloured_four_state_matches_typed():
    fa = _compare(model_coloured(), [('dx', 1), ('dy', 1)])
    assert fa['n_states'] == 4


def test_k3_tree_points_match_typed():
    # three external times: two segments between them, ties included
    pts = [(0.0, 0.4, -0.3), (0.0, 0.0, 0.7)]
    _compare(model_complex(), [('dx', 1), ('dx', 1), ('dy', 1)], max_ell=0,
             k=3, points=pts)


@pytest.mark.parametrize('ext', [
    [('dx', 1), ('dy', 1), ('dy', 1)],
    [('dx', 1), ('dx', 1), ('dx', 1)],      # repeated external field
])
def test_k3_one_loop_points_match_typed(ext):
    # The defective model keeps the typed reference small (G_yx = 0, y* = 0,
    # one vertex per field): ~4 s and < 0.5 GB.  A full two-field model
    # (model_complex) needs > 6 GB of Phase J memory for the typed path at
    # k=3, ell=1, more than a 16 GB machine's default budget.
    pts = [(0.0, 0.4, -0.3), (0.0, 0.0, 0.7)]
    _compare(model_defective(), ext, max_ell=1, k=3, points=pts)


def test_ksum_solve_is_exact_back_substitution():
    rng = np.random.default_rng(3)
    fam = FA.FieldAxisModel.__new__(FA.FieldAxisModel)
    n = 3
    T = np.triu(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    T[np.diag_indices(n)] = -1.0 - rng.random(n) + 0.3j * rng.normal(size=n)
    T[0, 1] = 25.0                          # strongly non-normal
    fam.n, fam.T, fam.Td, fam.Tu = n, T, np.diag(T).copy(), np.triu(T, 1)
    for p in (1, 2, 3):
        R = rng.normal(size=(n,) * p) + 1j * rng.normal(size=(n,) * p)
        M = np.zeros((n ** p, n ** p), dtype=complex)
        for ax in range(p):
            M += np.kron(np.kron(np.eye(n ** ax), T), np.eye(n ** (p - ax - 1)))
        ref = np.linalg.solve(M, R.ravel())
        got = fam.ksum_solve(R).ravel()
        assert np.max(np.abs(got - ref)) <= 1e-13 * np.max(np.abs(ref))


def test_prediagram_aut_order():
    from sage.all import DiGraph
    # a source feeding two leaves: the leaf swap is the only automorphism
    D = DiGraph([(2, 0), (2, 1)], multiedges=True)
    assert FA.prediagram_aut_order(D, [0, 1]) == 2
    # two parallel edges into a vertex: they can be swapped
    D2 = DiGraph([(2, 3), (2, 3), (3, 0), (4, 1), (4, 3)], multiedges=True)
    assert FA.prediagram_aut_order(D2, [0, 1]) == 2


def test_response_external_refused():
    with pytest.raises((FA.FieldAxisUnsupported, ValueError)):
        FA.field_axis_cumulants(model_nonsymmetric(), 2, 0,
                                [('dx', 1), ('xt', 1)], tau_grid=[0.0],
                                use_cache=False)

