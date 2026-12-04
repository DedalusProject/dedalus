"""
Test the cached-polynomial meridional NCC assembly of the shell basis against the Kronecker-Clenshaw evaluation it
replaces (kept here as the reference).
"""

import pytest
import numpy as np
from scipy import sparse
import dedalus.public as d3
from dedalus.core import basis
from dedalus.tools import clenshaw
from dedalus.libraries import dedalus_sphere


def build_shell(Nphi, Ntheta, Nr, k, dtype=np.complex128):
    coords = d3.SphericalCoordinates('phi', 'theta', 'r')
    dist = d3.Distributor(coords, dtype=dtype)
    shell = d3.ShellBasis(coords, shape=(Nphi, Ntheta, Nr), radii=(0.5, 1.5), k=k, dtype=dtype)
    return coords, shell


def reference_meridional(ncc_basis, arg_basis, coeff_vals, coeff_norms, cutoff):
    # The Kronecker-Clenshaw evaluation of ShellRadialBasis._last_axis_component_ncc_matrix (meridional branch) before the cached stacks
    ell = 0
    arg_radial_basis = arg_basis.radial_basis
    a_ncc = ncc_basis.k + ncc_basis.alpha[0]
    b_ncc = ncc_basis.k + ncc_basis.alpha[1]
    N = ncc_basis.n_size(ell)
    N0 = ncc_basis.n_size(0)
    Nmat = 3*((N0+1)//2) + ncc_basis.k
    J = arg_radial_basis.operator_matrix('Z', ell, 0, size=Nmat)
    A, B = clenshaw.jacobi_recursion(Nmat, a_ncc, b_ncc, J)
    f0 = dedalus_sphere.jacobi.polynomials(1, a_ncc, b_ncc, 1)[0] * sparse.identity(Nmat)
    prefactor = arg_radial_basis.jacobi_conversion(ell, dk=ncc_basis.k, size=Nmat)
    i0, i1 = coeff_vals[0].shape
    I0 = sparse.identity(i0)
    I1 = sparse.identity(i1)
    matrix = sparse.kron(I0, prefactor) @ clenshaw.kronecker_clenshaw(coeff_vals, coeff_norms, A, B, f0, cutoff=cutoff)
    dealias0 = sparse.kron(I0, sparse.eye(N, Nmat))
    dealias1 = sparse.kron(I1, sparse.eye(N, Nmat))
    return (dealias0 @ matrix @ dealias1.T).tocsr()


def assert_close(A, B):
    A = sparse.csr_matrix(A)
    B = sparse.csr_matrix(B)
    assert A.shape == B.shape
    scale = max(abs(B).max(), 1e-300)
    diff = abs(A - B).max() if (A - B).nnz else 0
    assert diff <= 1e-13 * scale


@pytest.mark.parametrize('Nr', [8, 13])
@pytest.mark.parametrize('k', [0, 1])
def test_meridional_component_ncc_matrix(Nr, k):
    coords, shell = build_shell(8, 6, Nr, k)
    rng = np.random.default_rng(7)
    i0, i1 = 7, 5
    nterms = shell.n_size(0)
    vals, norms = [], []
    for n in range(nterms):
        V = sparse.random(i0, i1, density=0.4, random_state=rng, dtype=np.complex128, format='csr')
        V = V + 1j*sparse.random(i0, i1, density=0.4, random_state=rng, format='csr')
        if n % 4 == 3:
            V = 1e-12 * V   # below the cutoff
        vals.append(V)
        norms.append(abs(V).max() if V.nnz else 0)
    norms = np.array(norms)
    cutoff = 1e-6
    new = basis.ShellRadialBasis._last_axis_component_ncc_matrix(None, shell, shell, shell, (vals, norms), (), (), (), (), (), (), cutoff=cutoff)
    ref = reference_meridional(shell, shell, vals, norms, cutoff)
    assert_close(new, ref)
