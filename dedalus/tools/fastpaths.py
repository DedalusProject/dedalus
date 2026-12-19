"""
Compiled fast paths for spherical problems.

Each entry point below returns True when it has done the work, and False when the caller must run its own (original)
code. The fast paths reproduce the original operations; differences are at round-off level (summation order), and the
cross product is bitwise identical. They are used only for real (float64) data and
never for adjoint fields or adjoint/JVP evaluations. Switch them off with [optimization] FAST_PATHS = False in
dedalus.cfg, or at runtime with dedalus.tools.fastpaths.ENABLED = False.

  ell_operate     SphericalEllOperator / SphericalCurl (grad, div, curl, lap, spherical Convert, ...): a block table per
                  operator and layout, applied by fast_kernels.apply_ell_blocks (each small radial CSR matrix applied to
                  all m of its block), instead of a Python loop over components and ells.
  dot_operate     DotProduct of two vectors over the same coordinate system: one pass, instead of np.einsum.
  cross_operate   CrossProduct: one pass for all three components, instead of three numexpr calls.
"""

import numpy as np
import numexpr as ne
from scipy import sparse
from ..tools.config import config

try:
    from ..libraries import fast_kernels as _kern
except ImportError:   # extension not built: everything falls back to the original code
    _kern = None

try:
    ENABLED = config['optimization'].getboolean('FAST_PATHS')
except KeyError:
    ENABLED = True
ENABLED = bool(ENABLED) and _kern is not None


# ---------------------------------------------------------------------------------------------------------
# Spherical ell operators

def _slice_bounds(s, n):
    if not isinstance(s, slice):
        return None
    start, stop, step = s.indices(n)
    if step != 1:
        return None
    return start, max(start, stop)


def _build_table(op, operand, out, curl_like):
    """Block table for dfast_kernels.apply_ell_blocks, or None if this case needs the stock code."""
    if curl_like:
        basis = op.input_basis
    else:
        basis = op.output_basis if op.input_basis is None else op.input_basis
    radial_basis = op.radial_basis
    axis = op.dist.last_axis(radial_basis)
    rank_in, rank_out = len(operand.tensorsig), len(out.tensorsig)
    if op.dist.dim != 3 or axis != 2 or operand.data.ndim != rank_in + 3 or out.data.ndim != rank_out + 3:
        return None
    tshape_in, tshape_out = operand.data.shape[:rank_in], out.data.shape[:rank_out]
    Nm_in, Nl_in, Nr_in = operand.data.shape[rank_in:]
    Nm_out, Nl_out, Nr_out = out.data.shape[rank_out:]
    if (Nm_in, Nl_in) != (Nm_out, Nl_out):
        return None
    csize_in, csize_out = Nm_in * Nl_in * Nr_in, Nm_out * Nl_out * Nr_out
    R_in = radial_basis.regularity_classes(operand.tensorsig)
    blocks, mats, IP, IX, DT = [], [], [], [], []
    p_off = d_off = 0
    mat_ids = {}
    keep = []   # hold source matrices so their ids stay unique while the table is built

    def add_matrix(M, key=None):
        nonlocal p_off, d_off
        if key is not None and key in mat_ids:
            return mat_ids[key]
        # copy=True: Dedalus caches these matrices and some are non-canonical; sum_duplicates on a shared
        # view would compact the cached arrays in place and corrupt them for every other user
        M = sparse.csr_matrix(M, copy=True)
        M.sum_duplicates()
        if M.nnz == 0:
            idx = -1
        else:
            mats.append((M.shape[0], p_off, d_off))
            IP.append(M.indptr.astype(np.int64)); IX.append(M.indices.astype(np.int64)); DT.append(M.data.astype(np.float64))
            p_off += M.shape[0] + 1; d_off += M.nnz
            idx = len(mats) - 1
        if key is not None:
            mat_ids[key] = idx
        return idx
    for regindex_in, regtotal_in in np.ndenumerate(R_in):
        for regindex_out in op.regindex_out(regindex_in):
            cin = (int(np.ravel_multi_index(regindex_in, tshape_in)) if rank_in else 0) * csize_in
            cout = (int(np.ravel_multi_index(regindex_out, tshape_out)) if rank_out else 0) * csize_out
            for ell, m_ind, ell_ind in basis.ell_maps(op.dist):
                if not (radial_basis.regularity_allowed(ell, regindex_in) and radial_basis.regularity_allowed(ell, regindex_out)):
                    continue
                mb, lb = _slice_bounds(m_ind, Nm_in), _slice_bounds(ell_ind, Nl_in)
                n_slice = radial_basis.n_slice(ell)
                nb_in, nb_out = _slice_bounds(n_slice, Nr_in), _slice_bounds(n_slice, Nr_out)
                if mb is None or lb is None or nb_in is None or nb_out is None:
                    return None
                (m0, m1), (l0, l1) = mb, lb
                if m1 <= m0 or l1 <= l0 or nb_in[1] <= nb_in[0] or nb_out[1] <= nb_out[0]:
                    continue
                A = op.radial_matrix(regindex_in, regindex_out, ell)
                keep.append(A)
                if A.shape != (nb_out[1] - nb_out[0], nb_in[1] - nb_in[0]):
                    return None
                if sparse.issparse(A):
                    Ar, Ai = A.real, A.imag
                else:
                    Ar, Ai = np.real(A), np.imag(A)
                if curl_like:
                    if (m1 - m0) % 2:
                        return None
                    ar, ai = add_matrix(Ar, (id(A), 'r')), add_matrix(Ai, (id(A), 'i'))
                    if ar < 0 and ai < 0:
                        continue
                    blocks.append((cin, cout, m0, m1, l0, l1, nb_in[0], nb_out[0], 1, ar, ai))
                else:
                    if (sparse.issparse(Ai) and Ai.nnz and np.any(Ai.data)) or (not sparse.issparse(Ai) and np.any(Ai)):
                        return None
                    ar = add_matrix(Ar, (id(A), 'r'))
                    if ar < 0:
                        continue
                    blocks.append((cin, cout, m0, m1, l0, l1, nb_in[0], nb_out[0], 0, ar, -1))
    if not blocks:
        blocks = np.zeros((0, 11), dtype=np.int64); mats_a = np.zeros((0, 3), dtype=np.int64)
        return (blocks, mats_a, np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1), Nl_in, Nr_in, Nl_out, Nr_out)
    return (np.array(blocks, dtype=np.int64), np.array(mats, dtype=np.int64),
            np.concatenate(IP), np.concatenate(IX), np.concatenate(DT), Nl_in, Nr_in, Nl_out, Nr_out)


_NOFAST = object()


def ell_operate(op, operand, out, curl_like):
    """Fast SphericalEllOperator/SphericalCurl._operate for float64 data (non-adjoint). Returns False if not handled."""
    if not ENABLED or op.dtype != np.float64 or op.input_basis is None:
        return False
    if not (operand.data.flags.c_contiguous and operand.data.dtype == np.float64):
        return False
    out.preset_layout(operand.layout)
    key = (operand.layout, operand.data.shape, out.data.shape)
    cache = op.__dict__.setdefault('_fast_tables', {})
    table = cache.get(key)
    if table is None:
        table = _build_table(op, operand, out, curl_like)
        cache[key] = _NOFAST if table is None else table
    if table is None or table is _NOFAST:
        return False
    o = out.data.reshape(-1)
    o.fill(0)
    blocks, mats, ip, ix, dt, Nl_in, Nr_in, Nl_out, Nr_out = table
    if blocks.shape[0]:
        _kern.apply_ell_blocks(operand.data.reshape(-1), o, blocks, mats, ip, ix, dt, Nl_in, Nr_in, Nl_out, Nr_out)
    return True


# ---------------------------------------------------------------------------------------------------------
# Products

_dot_exprs = {}


def dot_operate(op, out):
    """Fast DotProduct.operate for vector @ vector over the same coordinate system. Returns False if not handled."""
    if not ENABLED:
        return False
    arg0, arg1 = op.args
    if not (len(arg0.tensorsig) == 1 and len(arg1.tensorsig) == 1 and len(out.tensorsig) == 0
            and tuple(op.indices) == (0, 0) and arg0.tensorsig[0] is arg1.tensorsig[0]):
        return False
    out.preset_layout(arg0.layout)
    a = op.arg0_ghost_broadcaster.cast(arg0)
    b = op.arg1_ghost_broadcaster.cast(arg1)
    if out.data.size:
        n = arg0.tensorsig[0].dim
        o = out.data
        if (n == 3 and a.dtype == b.dtype == o.dtype == np.float64 and a.shape[1:] == b.shape[1:] == o.shape
                and a.flags.c_contiguous and b.flags.c_contiguous and o.flags.c_contiguous):
            _kern.dot3(a[0].reshape(-1), a[1].reshape(-1), a[2].reshape(-1), b[0].reshape(-1), b[1].reshape(-1), b[2].reshape(-1), o.reshape(-1))
        else:
            expr = _dot_exprs.get(n)
            if expr is None:
                expr = _dot_exprs[n] = ' + '.join('a%d*b%d' % (i, i) for i in range(n))
            local = {}
            for i in range(n):
                local['a%d' % i] = a[i]; local['b%d' % i] = b[i]
            ne.evaluate(expr, local_dict=local, out=out.data)
    return True


def cross_operate(op, out, right_handed):
    """Fast CrossProduct.operate_{right,left}_handed. Returns False if not handled (before any ghost cast)."""
    if not ENABLED:
        return False
    arg0, arg1 = op.args
    out.preset_layout(arg0.layout)
    a = op.arg0_ghost_broadcaster.cast(arg0)
    b = op.arg1_ghost_broadcaster.cast(arg1)
    o = out.data
    if (a.dtype == b.dtype == o.dtype == np.float64 and a.shape == b.shape == o.shape and o.shape[0] == 3
            and a.flags.c_contiguous and b.flags.c_contiguous and o.flags.c_contiguous):
        _kern.cross3(a[0].reshape(-1), a[1].reshape(-1), a[2].reshape(-1), b[0].reshape(-1), b[1].reshape(-1),
                     b[2].reshape(-1), o[0].reshape(-1), o[1].reshape(-1), o[2].reshape(-1), right_handed)
        return True
    # broadcasting or non-contiguous: the original numexpr expressions, on the already ghost-cast data
    data00, data01, data02 = a[0], a[1], a[2]
    data10, data11, data12 = b[0], b[1], b[2]
    if right_handed:
        ne.evaluate("data01*data12 - data02*data11", out=out.data[0])
        ne.evaluate("data02*data10 - data00*data12", out=out.data[1])
        ne.evaluate("data00*data11 - data01*data10", out=out.data[2])
    else:
        ne.evaluate("data02*data11 - data01*data12", out=out.data[0])
        ne.evaluate("data00*data12 - data02*data10", out=out.data[1])
        ne.evaluate("data01*data10 - data00*data11", out=out.data[2])
    return True
