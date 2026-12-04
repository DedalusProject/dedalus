"""
Test the cached-polynomial NCC assembly of the Jacobi bases against the sparse Clenshaw evaluation it replaces
(kept here as the reference).
"""

import pytest
import numpy as np
from scipy import sparse
import dedalus.public as d3
from dedalus.core import basis
from dedalus.tools import clenshaw
from dedalus.libraries import dedalus_sphere


def assert_close(A, B):
    A = sparse.csr_matrix(A)
    B = sparse.csr_matrix(B)
    assert A.shape == B.shape
    scale = max(abs(B).max(), 1e-300)
    diff = abs(A - B).max() if (A - B).nnz else 0
    assert diff <= 1e-13 * scale


def reference_jacobi(ncc_basis, arg_basis, out_basis, coeffs, cutoff):
    # Jacobi._last_axis_component_ncc_matrix before the cached stacks
    a_ncc, b_ncc = ncc_basis.a, ncc_basis.b
    N = arg_basis.size
    da = int(np.round(out_basis.a - arg_basis.a))
    db = int(np.round(out_basis.b - arg_basis.b))
    Nmat = 3*((N+1)//2) + min((N+1)//2, (da+db+1)//2)
    J = arg_basis.Jacobi_matrix(size=Nmat)
    A, B = clenshaw.jacobi_recursion(Nmat, a_ncc, b_ncc, J)
    f0 = dedalus_sphere.jacobi.polynomials(1, a_ncc, b_ncc, 1)[0] * sparse.identity(Nmat)
    matrix = clenshaw.matrix_clenshaw(coeffs.ravel(), A, B, f0, cutoff=cutoff)
    convert = basis.jacobi.conversion_matrix(Nmat, arg_basis.a, arg_basis.b, out_basis.a, out_basis.b)
    return (convert @ matrix)[:N, :N]


@pytest.mark.parametrize('N', [16, 33])
@pytest.mark.parametrize('kind', ['chebyshev', 'legendre'])
@pytest.mark.parametrize('dk', [0, 1, 2])
@pytest.mark.parametrize('dtype', [np.complex128, np.float64])
def test_jacobi_ncc_matrix(N, kind, dk, dtype):
    c = d3.Coordinate('z')
    d3.Distributor(c, dtype=dtype)
    arg = (d3.ChebyshevT if kind == 'chebyshev' else d3.Legendre)(c, size=N, bounds=(-1, 3))
    out = arg.derivative_basis(dk)
    rng = np.random.default_rng(3)
    coeffs = rng.standard_normal(N) + (1j*rng.standard_normal(N) if dtype == np.complex128 else 0)
    coeffs[2::5] *= 1e-12   # below the cutoff
    cutoff = 1e-6
    new = basis.Jacobi._last_axis_component_ncc_matrix(None, arg, arg, out, coeffs, None, None, None, None, None, None, cutoff)
    assert_close(new, reference_jacobi(arg, arg, out, coeffs, cutoff))
    zero = basis.Jacobi._last_axis_component_ncc_matrix(None, arg, arg, out, 1e-12*coeffs, None, None, None, None, None, None, cutoff)
    assert sparse.csr_matrix(zero).count_nonzero() == 0
