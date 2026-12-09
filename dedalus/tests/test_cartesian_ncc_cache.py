"""
Test the cached Cartesian NCC matrices: equal to freshly built ones, and rebuilt when the NCC data changes.
"""

import pytest
import numpy as np
import dedalus.public as d3
from dedalus.core import arithmetic


def _cartesian_ivp(dtype):
    c = d3.CartesianCoordinates('x', 'z')
    dist = d3.Distributor(c, dtype=dtype)
    Fourier = d3.RealFourier if dtype == np.float64 else d3.ComplexFourier
    xb = Fourier(c['x'], size=16, bounds=(0, 4))
    zb = d3.ChebyshevT(c['z'], size=12, bounds=(0, 1))
    b = dist.Field(name='b', bases=(xb, zb))
    u = dist.VectorField(c, name='u', bases=(xb, zb))
    p = dist.Field(name='p', bases=(xb, zb))
    tau_p = dist.Field(name='tau_p')
    tb1 = dist.Field(name='tb1', bases=xb); tb2 = dist.Field(name='tb2', bases=xb)
    tu1 = dist.VectorField(c, name='tu1', bases=xb); tu2 = dist.VectorField(c, name='tu2', bases=xb)
    x, z = dist.local_grids(xb, zb)
    ex, ez = c.unit_vector_fields(dist)
    rho0 = dist.Field(name='rho0', bases=zb); rho0['g'] = np.exp(-2*z)
    U0 = dist.VectorField(c, name='U0', bases=zb); U0['g'][0] = np.sin(np.pi*z)
    lift = lambda A: d3.Lift(A, zb.derivative_basis(1), -1)
    grad_u = d3.grad(u) + ez*lift(tu1)
    grad_b = d3.grad(b) + ez*lift(tb1)
    problem = d3.IVP([p, b, u, tau_p, tb1, tb2, tu1, tu2], namespace=locals())
    problem.add_equation("trace(grad_u) + tau_p = 0")
    problem.add_equation("rho0*dt(b) - div(grad_b) + lift(tb2) + U0@grad(b) = 0")
    problem.add_equation("dt(u) - div(grad_u) + grad(p) - rho0*b*ez + lift(tu2) + U0@grad(u) + u@grad(U0) = 0")
    problem.add_equation("b(z=0) = 0"); problem.add_equation("u(z=0) = 0")
    problem.add_equation("b(z=1) = 0"); problem.add_equation("u(z=1) = 0")
    problem.add_equation("integ(p) = 0")
    return problem, rho0, z


@pytest.mark.parametrize('dtype', [np.complex128, np.float64])
def test_cartesian_ncc_cache(dtype, monkeypatch):
    # cached matrices equal fresh ones, subproblem by subproblem
    problem, rho0, z = _cartesian_ivp(dtype)
    solver = problem.build_solver(d3.SBDF1)
    cached = [(sp.L_min.copy(), sp.M_min.copy()) for sp in solver.subproblems]
    monkeypatch.setattr(arithmetic.Product, 'build_cartesian_ncc_matrix', arithmetic.Product._build_cartesian_ncc_matrix)
    problem2, _, _ = _cartesian_ivp(dtype)
    solver2 = problem2.build_solver(d3.SBDF1)
    for (L, M), sp in zip(cached, solver2.subproblems):
        assert (abs(L - sp.L_min).max() if (L - sp.L_min).nnz else 0) == 0
        assert (abs(M - sp.M_min).max() if (M - sp.M_min).nnz else 0) == 0


def test_cartesian_ncc_cache_follows_data():
    # changing the NCC field and rebuilding gives the new matrices, not the cached old ones
    problem, rho0, z = _cartesian_ivp(np.complex128)
    solver = problem.build_solver(d3.SBDF1)
    sp = solver.subproblems[1]
    M_old = sp.M_min.copy()
    rho0['g'] = np.exp(-3*z)
    solver.build_matrices(solver.subproblems, ['M', 'L'])
    M_new = sp.M_min.copy()
    assert abs(M_new - M_old).max() > 1e-3
    problem3, rho3, z3 = _cartesian_ivp(np.complex128)
    rho3['g'] = np.exp(-3*z3)
    fresh = problem3.build_solver(d3.SBDF1).subproblems[1].M_min
    assert (abs(M_new - fresh).max() if (M_new - fresh).nnz else 0) <= 1e-14 * abs(fresh).max()
