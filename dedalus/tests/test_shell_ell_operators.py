"""
Test the shell derivative operators built from their ell-independent pieces against the operator algebra
(kept here as the reference).
"""

import pytest
import numpy as np
from scipy import sparse
import dedalus.public as d3
from dedalus.libraries import dedalus_sphere


def reference_ell_operator(radii, alpha, k, op, l, size):
    # ShellRadialBasis._ell_operator_matrix before the ell-linear pieces
    if op in ['D+', 'D-']:
        p = int(op[-1]+'1')
        operator = dedalus_sphere.shell.operator(3, radii, 'D', alpha)(p, l)
    else:
        D = dedalus_sphere.shell.operator(3, radii, 'D', alpha)
        operator = D(-1, l+1) @ D(+1, l)
    return operator(size, k).square.astype(np.float64)


@pytest.mark.parametrize('radii', [(0.5, 1.5), (1, 3)])
@pytest.mark.parametrize('alpha', [(-0.5, -0.5), (0, 0)])
@pytest.mark.parametrize('k', [0, 1, 2])
@pytest.mark.parametrize('size', [9, 16])
@pytest.mark.parametrize('op', ['D+', 'D-', 'L'])
def test_shell_ell_operators(radii, alpha, k, size, op):
    c = d3.SphericalCoordinates('phi', 'theta', 'r')
    d3.Distributor(c, dtype=np.complex128)
    shell = d3.ShellBasis(c, (8, 6, size), radii=radii, alpha=alpha, k=k, dtype=np.complex128)
    rb = shell.radial_basis
    for l in [0, 1, 2, 5, 17, 40]:
        new = sparse.csr_matrix(rb._ell_operator_matrix(op, l, size))
        ref = sparse.csr_matrix(reference_ell_operator(radii, alpha, k, op, l, size))
        scale = max(abs(ref).max(), 1e-300)
        assert new.shape == ref.shape
        assert (abs(new - ref).max() if (new - ref).nnz else 0) <= 1e-13 * scale
