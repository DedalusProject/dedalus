"""
Test the cached-polynomial NCC assembly of the sphere basis against the sparse Clenshaw evaluation it replaces
(kept here as the reference).
"""

import pytest
import numpy as np
from scipy import sparse
import dedalus.public as d3
from dedalus.core import basis
from dedalus.tools import clenshaw
from dedalus.libraries import dedalus_sphere


class FakeSubproblem:
    def __init__(self, m):
        self.group = (m, None, None)


def build_shell(Nphi, Ntheta, Nr, k, dtype=np.complex128):
    coords = d3.SphericalCoordinates('phi', 'theta', 'r')
    dist = d3.Distributor(coords, dtype=dtype)
    shell = d3.ShellBasis(coords, shape=(Nphi, Ntheta, Nr), radii=(0.5, 1.5), k=k, dtype=dtype)
    return coords, shell


def reference_S2(subproblem, ncc_basis, arg_basis, out_basis, coeffs, ncc_comp, arg_comp, out_comp, ncc_ts, arg_ts, out_ts, cutoff):
    # The sparse Clenshaw evaluation of SphereBasis._last_axis_component_ncc_matrix (complex branch) before the cached stacks
    m = subproblem.group[0]
    s_arg = out_basis.spintotal(arg_ts, arg_comp)
    s_ncc = out_basis.spintotal(ncc_ts, ncc_comp)
    s_out = out_basis.spintotal(out_ts, out_comp)
    a_ncc = b_ncc = abs(s_ncc)
    N = ncc_basis.ell_size(m)
    N0 = ncc_basis.ell_size(0)
    Nmat = 3*((N0+1)//2)
    J = arg_basis.operator_matrix('Cos', m, s_arg, size=Nmat)
    A, B = clenshaw.jacobi_recursion(Nmat, a_ncc, b_ncc, J)
    f0 = dedalus_sphere.jacobi.polynomials(1, a_ncc, b_ncc, 1)[0] * sparse.identity(Nmat)
    prefactor = ncc_basis.sine_multiplication_matrix(m, s_arg, s_ncc, size=Nmat)
    c = coeffs.ravel()[abs(s_ncc):N0]
    lmin_out = max(abs(s_out) - abs(m), 0)
    lmin_arg = max(abs(s_arg) - abs(m), 0)
    matrix = sparse.lil_matrix((N, N), dtype=np.complex128)
    matrix[lmin_out:, lmin_arg:] = (prefactor @ clenshaw.matrix_clenshaw(c, A, B, f0, cutoff=cutoff))[:N-lmin_out, :N-lmin_arg]
    if m < 0:
        matrix = matrix[::-1, ::-1]
    return matrix.tocsr()


def assert_close(A, B):
    A = sparse.csr_matrix(A)
    B = sparse.csr_matrix(B)
    assert A.shape == B.shape
    scale = max(abs(B).max(), 1e-300)
    diff = abs(A - B).max() if (A - B).nnz else 0
    assert diff <= 1e-13 * scale


@pytest.mark.parametrize('Ntheta', [12, 17])
@pytest.mark.parametrize('m', [0, 1, 3, -2])
@pytest.mark.parametrize('ncc_comp', [None, 0, 1])
@pytest.mark.parametrize('arg_comp', [None, 0, 2])
def test_S2_component_ncc_matrix(Ntheta, m, ncc_comp, arg_comp):
    coords, shell = build_shell(2*Ntheta, Ntheta, 8, 0)
    S2 = shell.S2_basis()
    rng = np.random.default_rng(42)
    ncc_ts = () if ncc_comp is None else (coords,)
    arg_ts = () if arg_comp is None else (coords,)
    nc = () if ncc_comp is None else (ncc_comp,)
    ac = () if arg_comp is None else (arg_comp,)
    out_ts, oc = arg_ts, ac
    N0 = S2.ell_size(0)
    coeffs = rng.standard_normal(N0) + 1j*rng.standard_normal(N0)
    coeffs[N0//2] = 1e-12   # below the cutoff
    sp = FakeSubproblem(m)
    cutoff = 1e-6
    new = basis.SphereBasis._last_axis_component_ncc_matrix(sp, S2, S2, S2, coeffs, nc, ac, oc, ncc_ts, arg_ts, out_ts, cutoff)
    ref = reference_S2(sp, S2, S2, S2, coeffs, nc, ac, oc, ncc_ts, arg_ts, out_ts, cutoff)
    assert_close(new, ref)
