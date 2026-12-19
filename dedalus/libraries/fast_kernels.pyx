# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Compiled kernels for dedalus.tools.fastpaths.

apply_ell_blocks applies, for every block of a spherical ell-operator, a small CSR radial matrix along the
last (radial) axis of the coefficient data, for all m (and ell positions) in the block. Data are flat views of
C-contiguous arrays with shape (components..., Nm, Nl, Nr); the radial axis is last.

Block table columns (int64), one row per (regindex_in, regindex_out, ell):
  0 comp_in_off   flat offset of the input component
  1 comp_out_off  flat offset of the output component
  2 m0, 3 m1      local m-axis range
  4 l0, 5 l1      local ell-axis range
  6 n0_in, 7 n0_out  radial start index in input / output
  8 kind          0: real matrix A; 1: complex matrix on (cos, -sin) pairs along m (real dtype curl)
  9 a_r           index of the real-part CSR in the matrix table
  10 a_i          index of the imaginary-part CSR (kind 1), or -1
Matrix table (int64), one row per CSR: 0 row count, 1 indptr offset, 2 indices/data offset.
"""
import numpy as np
cimport numpy as cnp
from libc.stdint cimport int64_t


cdef inline void _csr_apply_add(const int64_t nrow, const int64_t[::1] indptr, const int64_t[::1] indices,
                                const double[::1] data, const int64_t p0, const int64_t d0,
                                const double[::1] x, const int64_t xoff, double[::1] y, const int64_t yoff,
                                const double sign) noexcept nogil:
    cdef int64_t i, k
    cdef double acc
    for i in range(nrow):
        acc = 0.0
        for k in range(indptr[p0 + i], indptr[p0 + i + 1]):
            acc = acc + data[d0 + k] * x[xoff + indices[d0 + k]]
        y[yoff + i] += sign * acc


def apply_ell_blocks(const double[::1] x, double[::1] y,
                     const int64_t[:, ::1] blocks, const int64_t[:, ::1] mats,
                     const int64_t[::1] indptr, const int64_t[::1] indices, const double[::1] data,
                     int64_t Nl_in, int64_t Nr_in, int64_t Nl_out, int64_t Nr_out):
    """y (zeroed by caller) += blockwise radial matrices applied to x."""
    cdef int64_t b, m, l, nb = blocks.shape[0]
    cdef int64_t cin, cout, m0, m1, l0, l1, n0i, n0o, kind, ar, ai
    cdef int64_t nrow_r, p_r, d_r, nrow_i, p_i, d_i
    cdef int64_t xo, yo, xo2, yo2
    with nogil:
        for b in range(nb):
            cin = blocks[b, 0]; cout = blocks[b, 1]
            m0 = blocks[b, 2]; m1 = blocks[b, 3]; l0 = blocks[b, 4]; l1 = blocks[b, 5]
            n0i = blocks[b, 6]; n0o = blocks[b, 7]; kind = blocks[b, 8]; ar = blocks[b, 9]; ai = blocks[b, 10]
            nrow_r = 0; p_r = 0; d_r = 0
            if ar >= 0:
                nrow_r = mats[ar, 0]; p_r = mats[ar, 1]; d_r = mats[ar, 2]
            if kind == 0:
                for m in range(m0, m1):
                    for l in range(l0, l1):
                        xo = cin + (m * Nl_in + l) * Nr_in + n0i
                        yo = cout + (m * Nl_out + l) * Nr_out + n0o
                        _csr_apply_add(nrow_r, indptr, indices, data, p_r, d_r, x, xo, y, yo, 1.0)
            else:
                # pairs (cos, msin) at (m, m+1), m1 - m0 even (checked when the table is built):
                # out_cos += Ar cos - Ai msin ; out_msin += Ai cos + Ar msin
                m = m0
                while m < m1:
                    for l in range(l0, l1):
                        xo = cin + (m * Nl_in + l) * Nr_in + n0i          # cos input
                        xo2 = cin + ((m + 1) * Nl_in + l) * Nr_in + n0i   # msin input
                        yo = cout + (m * Nl_out + l) * Nr_out + n0o
                        yo2 = cout + ((m + 1) * Nl_out + l) * Nr_out + n0o
                        if ar >= 0:
                            _csr_apply_add(nrow_r, indptr, indices, data, p_r, d_r, x, xo, y, yo, 1.0)
                            _csr_apply_add(nrow_r, indptr, indices, data, p_r, d_r, x, xo2, y, yo2, 1.0)
                        if ai >= 0:
                            nrow_i = mats[ai, 0]; p_i = mats[ai, 1]; d_i = mats[ai, 2]
                            _csr_apply_add(nrow_i, indptr, indices, data, p_i, d_i, x, xo2, y, yo, -1.0)
                            _csr_apply_add(nrow_i, indptr, indices, data, p_i, d_i, x, xo, y, yo2, 1.0)
                    m = m + 2


# ---------------------------------------------------------------------------------------------------------
# Grid-space products. Same operation order as Dedalus's numexpr strings
# ("x*y - z*w" for each cross component; left-to-right sum for dot); compiled without FMA contraction.

def cross3(const double[::1] a0, const double[::1] a1, const double[::1] a2,
           const double[::1] b0, const double[::1] b1, const double[::1] b2,
           double[::1] o0, double[::1] o1, double[::1] o2, bint right_handed):
    cdef Py_ssize_t i, n = o0.shape[0]
    cdef double x0, x1, x2, y0, y1, y2
    with nogil:
        if right_handed:
            for i in range(n):
                x0 = a0[i]; x1 = a1[i]; x2 = a2[i]; y0 = b0[i]; y1 = b1[i]; y2 = b2[i]
                o0[i] = x1 * y2 - x2 * y1
                o1[i] = x2 * y0 - x0 * y2
                o2[i] = x0 * y1 - x1 * y0
        else:
            for i in range(n):
                x0 = a0[i]; x1 = a1[i]; x2 = a2[i]; y0 = b0[i]; y1 = b1[i]; y2 = b2[i]
                o0[i] = x2 * y1 - x1 * y2
                o1[i] = x0 * y2 - x2 * y0
                o2[i] = x1 * y0 - x0 * y1


def dot3(const double[::1] a0, const double[::1] a1, const double[::1] a2,
         const double[::1] b0, const double[::1] b1, const double[::1] b2, double[::1] o):
    cdef Py_ssize_t i, n = o.shape[0]
    with nogil:
        for i in range(n):
            o[i] = a0[i] * b0[i] + a1[i] * b1[i] + a2[i] * b2[i]
