"""
Test the vectorized Distributor.local_groupset_slices against the previous per-block search (kept here as the
reference).
"""

import itertools
import pytest
import numpy as np
import dedalus.public as d3


def reference_groupset_slices(layout, groupset, domain, scales):
    # Distributor.local_groupset_slices before the vectorization (one np.any per group-shaped block)
    groups = layout.local_group_arrays(domain, scales)
    dim = groups.shape[0]
    group_shape = layout.group_shape(domain)
    selections = np.ones(groups[0].shape, dtype=int)
    for i, subgroup in enumerate(groupset):
        if subgroup is not None:
            selections *= (subgroup == groups[i])
    slices = []
    for i, subgroup in enumerate(groupset):
        if subgroup is None:
            subslices = [slice(None)]
        else:
            subslices = [slice(j, j+group_shape[i]) for j in range(0, groups.shape[i+1], group_shape[i])]
        slices.append(subslices)
    group_slices = []
    for s in itertools.product(*slices):
        sliced_selections = selections[tuple(s)]
        if np.any(sliced_selections):
            lefts = list(map(np.min, np.where(sliced_selections)))
            rights = list(map(np.max, np.where(sliced_selections)))
            group_slice = []
            for i in range(dim):
                if s[i] != slice(None):
                    group_slice.append(s[i])
                else:
                    group_slice.append(slice(lefts[i], rights[i]+1))
            group_slices.append(tuple(group_slice))
    return group_slices


def _problem(geometry, dtype):
    if geometry == 'cartesian':
        c = d3.CartesianCoordinates('x', 'y', 'z')
        dist = d3.Distributor(c, dtype=dtype)
        Fourier = d3.RealFourier if dtype == np.float64 else d3.ComplexFourier
        bases = (Fourier(c['x'], 8, bounds=(0, 1)), Fourier(c['y'], 6, bounds=(0, 1)), d3.ChebyshevT(c['z'], 10, bounds=(0, 1)))
        edge = bases[:2]
    elif geometry in ('shell', 'ball'):
        c = d3.SphericalCoordinates('phi', 'theta', 'r')
        dist = d3.Distributor(c, dtype=dtype)
        b = (d3.ShellBasis(c, (8, 6, 10), radii=(0.5, 1.5), dtype=dtype) if geometry == 'shell'
             else d3.BallBasis(c, (8, 6, 10), radius=1, dtype=dtype))
        bases, edge = (b,), (b.S2_basis(),)
    elif geometry in ('disk', 'annulus'):
        c = d3.PolarCoordinates('phi', 'r')
        dist = d3.Distributor(c, dtype=dtype)
        b = (d3.DiskBasis(c, (8, 10), radius=1, dtype=dtype) if geometry == 'disk'
             else d3.AnnulusBasis(c, (8, 10), radii=(0.5, 1.5), dtype=dtype))
        bases, edge = (b,), (b.S1_basis(),)
    else:
        c = d3.S2Coordinates('phi', 'theta')
        dist = d3.Distributor(c, dtype=dtype)
        bases, edge = (d3.SphereBasis(c, (8, 6), radius=1, dtype=dtype),), ()
    f = dist.Field(name='f', bases=bases)
    u = dist.VectorField(c, name='u', bases=bases)
    t = dist.VectorField(c, name='t', bases=edge) if edge else dist.Field(name='t')
    s = dist.Field(name='s')
    return dist, [f, u, t, s]


@pytest.mark.parametrize('geometry', ['cartesian', 'shell', 'ball', 'disk', 'annulus', 'sphere'])
@pytest.mark.parametrize('dtype', [np.complex128, np.float64])
def test_groupset_slices(geometry, dtype):
    dist, fields = _problem(geometry, dtype)
    layout = dist.coeff_layout
    domains = {f.domain for f in fields}
    groupsets = set()
    for domain in domains:
        for coupling in itertools.product([False, True], repeat=dist.dim):
            groupsets |= set(layout.local_groupsets(tuple(coupling), domain, scales=1))
    assert groupsets
    for domain in domains:
        for groupset in groupsets:
            assert layout.local_groupset_slices(groupset, domain, scales=1) == reference_groupset_slices(layout, groupset, domain, 1)
