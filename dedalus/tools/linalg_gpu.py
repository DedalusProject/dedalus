"""Linear algebra routines using cupy."""

import numpy as np
try:
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import cupyx.scipy.sparse.linalg as cupy_spla
    from cupyx import jit
    cupy_available = True
except ImportError:
    # Mock jit so module can still be imported without cupy
    class jit:
        @staticmethod
        def rawkernel():
            def decorator(func):
                return func
            return decorator
    cupy_available = False


def cupy_apply_csr(matrix, array, axis, out):
    """Apply CSR matrix to arbitrary axis of array."""
    if not cupy_available:
        raise ImportError("cupy must be installed to use GPU linear algebra")
    # Check matrix format
    if not isinstance(matrix, csp.csr_matrix):
        # TODO: avoid this explicit conversion
        print('WARNING: converting matrix to CSR format')
        matrix = csp.csr_matrix(matrix)
        #raise ValueError("Matrix must be in CSR format.")
    # Switch by dimension
    ndim = array.ndim
    if ndim == 1:
        if axis == 0:
            out[:] = matrix.dot(array)
        else:
            raise ValueError("axis must be 0 for 1D arrays")
    elif ndim == 2:
        if axis == 0:
            if array.shape[1] == 1:
                out[:,0] = matrix.dot(array[:,0])
            else:
                out[:] = matrix.dot(array)
        elif axis == 1:
            if array.shape[0] == 1:
                out[0,:] = matrix.dot(array[0,:])
            else:
                out[:] = matrix.dot(array.T).T
        else:
            raise ValueError("axis must be 0 or 1 for 2D arrays")
    else:
        # Treat as 3D array with specified axis in the middle
        # Compute equivalent shape (N1, N2, N3)
        if ndim == 3 and axis == 1:
            N1, N2, N3 = array.shape
        else:
            N1 = int(np.prod(array.shape[:axis]))
            N2 = array.shape[axis]
            N3 = int(np.prod(array.shape[axis+1:]))
        # Dispatch to cupy routines
        if N1 == 1:
            if N3 == 1:
                # (1, N2, 1) -> (N2,)
                x1 = array.reshape((N2,))
                temp = matrix.dot(x1)
                out[:] = temp.reshape(out.shape)
            else:
                # (1, N2, N3) -> (N2, N3)
                x2 = array.reshape((N2, N3))
                temp = matrix.dot(x2)
                out[:] = temp.reshape(out.shape)
        else:
            if N3 == 1:
                # (N1, N2, 1) -> (N1, N2)
                x2 = array.reshape((N1, N2))
                temp = matrix.dot(x2.T).T
                out[:] = temp.reshape(out.shape)
            else:
                # (N1, N2, N3)
                x3 = array.reshape((N1, N2, N3))
                y3 = out.reshape((N1, matrix.shape[0], N3))
                cupy_apply_csr_mid(matrix, x3, y3)


@jit.rawkernel()
def apply_csr_mid_kernel(data, indices, indptr, x3, y3, N1, N2i, N2o, N3):
    n1 = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x # batch index
    n3 = jit.blockIdx.y * jit.blockDim.y + jit.threadIdx.y # output column index
    if n1 >= N1 or n3 >= N3:
        return
    # Loop over output rows = CSR matrix rows
    for i in range(N2o):
        acc = 0 * y3[n1, i, n3] # get right type
        start = indptr[i]
        end = indptr[i + 1]
        for k in range(start, end):
            j = indices[k]
            acc += data[k] * x3[n1, j, n3]
        y3[n1, i, n3] = acc

def cupy_apply_csr_mid(matrix, array, out):
    N1, N2i, N3 = array.shape
    N2o = matrix.shape[0]
    N1 = cp.uint32(N1)
    N2i = cp.uint32(N2i)
    N3 = cp.uint32(N3)
    N2o = cp.uint32(N2o)
    # Choose thread/block config
    threads_y = min(1024, N3) # maximize concurrency along n3
    threads_x = 1024 // threads_y # make block have 1024 threads
    blockdim = (threads_x, threads_y)
    blocks_x = (N1 + threads_x - 1) // threads_x
    blocks_y = (N3 + threads_y - 1) // threads_y
    griddim = (blocks_x, blocks_y)
    # Launch kernel
    apply_csr_mid_kernel(griddim, blockdim, (matrix.data, matrix.indices, matrix.indptr, array, out, N1, N2i, N2o, N3))


class SpSM:
    """
    SpSM info for fixed CSR factor, orientation, and dense matrix shape.
    The factor must remain immutable. Calls must be serialized on one stream.
    """
    def __init__(self, A, b, out, lower=True, unit_diag=False, trans='N', alpha=1):
        from cupyx import cusparse
        from cupyx.cusparse import SpMatDescriptor, DnMatDescriptor
        from cupy_backends.cuda.libs import cusparse as cs
        from cupy._core import _dtype
        from cupy.cuda import device
        if not cusparse.check_availability('spsm'):
            raise RuntimeError('SpSM is not available')
        if trans not in ('N', 'T'):
            raise ValueError('Expected N or T')
        self.A = A.tocsr()
        self.A.sum_duplicates()
        self.A.sort_indices()
        self.b, self.out = b, out
        if (A.shape[0] != A.shape[1] or b.ndim != 2 or b.shape != out.shape
                or b.shape[0] != A.shape[0] or b.dtype != A.dtype or out.dtype != A.dtype
                or not b.flags.c_contiguous or not out.flags.c_contiguous):
            raise ValueError('Invalid SpSM matrix or buffers')
        if A.dtype.char not in 'fdFD':
            raise TypeError('Unsupported SpSM dtype')
        self.cs = cs
        self.handle = device.get_cusparse_handle()
        self.alpha = np.array(alpha, dtype=A.dtype)
        dtype = _dtype.to_cuda_dtype(A.dtype)
        self.mat_a = SpMatDescriptor.create(self.A)
        self.mat_a.set_attribute(cs.CUSPARSE_SPMAT_FILL_MODE,
            cs.CUSPARSE_FILL_MODE_LOWER if lower else cs.CUSPARSE_FILL_MODE_UPPER)
        self.mat_a.set_attribute(cs.CUSPARSE_SPMAT_DIAG_TYPE,
            cs.CUSPARSE_DIAG_TYPE_UNIT if unit_diag else cs.CUSPARSE_DIAG_TYPE_NON_UNIT)
        def dense(x):
            m, n = x.shape
            return DnMatDescriptor(cs.createDnMat(m, n, n, x.data.ptr, dtype,
                cs.CUSPARSE_ORDER_ROW), cs.dnMatGet, cs.destroyDnMat)
        self.mat_b, self.mat_c = dense(b), dense(out)
        self.descr = cs.spSM_createDescr()
        self.args = (self.handle,
            cs.CUSPARSE_OPERATION_NON_TRANSPOSE if trans == 'N' else cs.CUSPARSE_OPERATION_TRANSPOSE,
            cs.CUSPARSE_OPERATION_NON_TRANSPOSE, self.alpha.ctypes.data,
            self.mat_a.desc, self.mat_b.desc, self.mat_c.desc, dtype,
            cs.CUSPARSE_SPSM_ALG_DEFAULT, self.descr)
        size = cs.spSM_bufferSize(*self.args)
        self.buffer = cp.empty(size, dtype=cp.int8)
        cs.spSM_analysis(*self.args, self.buffer.data.ptr)

    def solve(self, b=None, out=None):
        # Update pointers without repeating symbolic analysis.
        b = self.b if b is None else b
        out = self.out if out is None else out
        if (b.shape != self.b.shape or out.shape != self.out.shape
                or b.dtype != self.A.dtype or out.dtype != self.A.dtype
                or not b.flags.c_contiguous or not out.flags.c_contiguous):
            raise ValueError('Invalid SpSM buffers')
        if b.data.ptr == out.data.ptr:
            raise ValueError('SpSM requires distinct buffers')
        if b.data.ptr != self.b.data.ptr:
            self.cs.dnMatSetValues(self.mat_b.desc, b.data.ptr)
        if out.data.ptr != self.out.data.ptr:
            self.cs.dnMatSetValues(self.mat_c.desc, out.data.ptr)
        self.b, self.out = b, out
        # Preserve the original implementation's zero-output workaround.
        self.out.fill(0)
        self.cs.spSM_solve(*self.args, self.buffer.data.ptr)
        return self.out

    def __del__(self):
        descr = getattr(self, 'descr', None)
        if descr is not None:
            try:
                self.cs.spSM_destroyDescr(descr)
            except Exception:
                pass


if cupy_available:
    _gather = cp.ElementwiseKernel(
        'raw T x, raw I p, int64 n', 'U y',
        'y = x[p[i / n] * n + i % n]', 'dedalus_spsm_gather')
    _gather_conj = cp.ElementwiseKernel(
        'raw T x, raw I p, int64 n', 'U y',
        'y = conj(x[p[i / n] * n + i % n])', 'dedalus_spsm_gather_conj')


def copy_permuted(x, out, perm=None, conjugate=False):
    if perm is None:
        if conjugate:
            cp.conjugate(x, out=out, casting='unsafe')
        else:
            cp.copyto(out, x, casting='unsafe')
    elif out.flags.c_contiguous:
        x = cp.ascontiguousarray(x)
        kernel = _gather_conj if conjugate else _gather
        kernel(x, perm, x.shape[1], out)
    else:
        tmp = x[perm]
        if conjugate:
            cp.conjugate(tmp, out=tmp)
        out[...] = tmp


class CupyTriangularSolver:
    """
    Immutable triangular factor with lazy SpSM analysis per RHS size/mode.

    Directly uses contiguous caller buffers when possible. Noncontiguous inputs/outputs and Hermitian solves use reusable staging buffers. Calls on one instance must be serialized on one stream.
    """
    def __init__(self, matrix, lower=False, unit_diagonal=False):
        self.matrix = csp.csr_matrix(matrix, copy=True)
        self.matrix.sum_duplicates()
        self.matrix.sort_indices()
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError('Matrix must be square')
        if self.matrix.dtype.char not in 'fdFD':
            raise TypeError('Unsupported matrix dtype')
        self.lower = lower
        self.unit_diagonal = unit_diagonal
        self.solvers = {}
        self.workspace = {}

    def _work(self, shape, name):
        """Allocate or reuse a workspace buffer for a given shape and name."""
        key = (shape, name)
        if key not in self.workspace:
            self.workspace[key] = cp.empty(shape, dtype=self.matrix.dtype)
        return self.workspace[key]

    def solve(self, b, trans='N', out=None, *, lower=None, unit_diagonal=None, overwrite_A=False, overwrite_b=False):
        """Solve N, T or H; legacy structural keywords remain supported."""
        if not isinstance(b, cp.ndarray):
            raise TypeError('b must be a cupy.ndarray')
        if b.ndim not in (1, 2) or b.shape[0] != self.matrix.shape[0]:
            raise ValueError('Invalid RHS shape')
        if b.dtype != self.matrix.dtype:
            raise TypeError('RHS dtype mismatch')
        if trans not in ('N', 'T', 'H'):
            raise ValueError('Invalid transpose mode')
        if out is None:
            out = cp.empty(b.shape, dtype=b.dtype)
        if not isinstance(out, cp.ndarray) or out.shape != b.shape or out.dtype != b.dtype:
            raise ValueError('Invalid output')
        if not b.size:
            return out
        shape = (b.shape[0], 1 if b.ndim == 1 else b.shape[1])
        conjugate = trans == 'H' and b.dtype.kind == 'c'
        orientation = 'N' if trans == 'N' else 'T'
        lower = self.lower if lower is None else lower
        unit = self.unit_diagonal if unit_diagonal is None else unit_diagonal
        # Separate rhs buffer if necessary
        overlap = cp.may_share_memory(b, out)
        if conjugate or not rhs.flags.c_contiguous or overlap:
            rhs = self._work(shape, 'rhs')
            if conjugate:
                cp.conjugate(b.reshape(shape), out=rhs)
            else:
                rhs[...] = b.reshape(shape)
        else:
            rhs = b.reshape(shape)
        # Separate solution buffer if necessary
        if conjugate or not out.flags.c_contiguous:
            sol = self._work(shape, 'sol')
        else:
            sol = out.reshape(shape)
        # Solve using cached SpSMs
        key = (shape[1], orientation, lower, unit)
        if key not in self.solvers:
            self.solvers[key] = SpSM(self.matrix, rhs, sol, lower, unit, orientation)
        self.solvers[key].solve(rhs, sol)
        # Copy back to output if necessary
        if conjugate:
            cp.conjugate(sol.reshape(b.shape), out=out)
        elif not out.flags.c_contiguous:
            out[...] = sol.reshape(b.shape)
        return out


def cupy_solve_upper_csr(matrix, array, axis, out):
    """Solve upper triangular CSR matrix along specified axis of an array."""
    # Switch by dimension
    ndim = array.ndim
    if ndim == 1:
        if axis == 0:
            cupy_solve_upper_csr_vec(matrix, array, out)
        else:
            raise ValueError("axis must be 0 for 1D arrays")
    elif ndim == 2:
        if axis == 0:
            if array.shape[1] == 1:
                cupy_solve_upper_csr_vec(matrix, array[:,0], out[:,0])
            else:
                cupy_solve_upper_csr_first(matrix, array, out)
        elif axis == 1:
            if array.shape[0] == 1:
                cupy_solve_upper_csr_vec(matrix, array[0,:], out[0,:])
            else:
                cupy_solve_upper_csr_last(matrix, array, out)
        else:
            raise ValueError("axis must be 0 or 1 for 2D arrays")
    else:
        # Treat as 3D array with specified axis in the middle
        # Compute equivalent shape (N1, N2, N3)
        if ndim == 3 and axis == 1:
            N1 = array.shape[0]
            N2 = array.shape[1]
            N3 = array.shape[2]
        else:
            N1 = int(np.prod(array.shape[:axis]))
            N2 = array.shape[axis]
            N3 = int(np.prod(array.shape[axis+1:]))
        # Dispatch to cupy routines
        if N1 == 1:
            if N3 == 1:
                # (1, N2, 1) -> (N2,)
                x1 = array.reshape((N2,))
                y1 = out.reshape((N2,))
                cupy_solve_upper_csr_vec(matrix, x1, y1)
            else:
                # (1, N2, N3) -> (N2, N3)
                x2 = array.reshape((N2, N3))
                y2 = out.reshape((N2, N3))
                cupy_solve_upper_csr_first(matrix, x2, y2)
        else:
            if N3 == 1:
                # (N1, N2, 1) -> (N1, N2)
                x2 = array.reshape((N1, N2))
                y2 = out.reshape((N1, N2))
                cupy_solve_upper_csr_last(matrix, x2, y2)
            else:
                # (N1, N2, N3)
                x3 = array.reshape((N1, N2, N3))
                y3 = out.reshape((N1, N2, N3))
                cupy_solve_upper_csr_mid(matrix, x3, y3)


def cupy_solve_upper_csr_vec(matrix, vec, out):
    """Solve upper triangular CSR matrix along a vector."""
    out[:] = matrix.solve(vec, lower=False)


def cupy_solve_upper_csr_first(matrix, array, out):
    """Solve upper triangular CSR matrix along first axis of 2D array."""
    out[:] = matrix.solve(array, lower=False)


def cupy_solve_upper_csr_last(matrix, array, out):
    """Solve upper triangular CSR matrix along last axis of 2D array."""
    out.T[:] = matrix.solve(array.T, lower=False)


def cupy_solve_upper_csr_mid(matrix, array, out):
    """Solve upper triangular CSR matrix along middle axis of 3D array."""
    raise NotImplementedError
