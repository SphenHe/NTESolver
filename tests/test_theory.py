import numpy as np
import pytest

from sn import load
from verify import absorption_check, absorption_exact, scattering_check


def test_absorption_convergence():
    coarse, fine = absorption_check(load(), (40, 80))['meshes']
    assert 0 < fine['relative_l1'] < coarse['relative_l1'] < .011
    assert max(row['relative_linf'] for row in (coarse, fine)) < .08
    assert coarse['corner_reference'] == pytest.approx(2.26815787642e14, rel=1e-10)


def test_absorption_rectangular_cells():
    # 非方形区域、不同单位源强和截面；细单元平均后应还原粗单元解析值。
    params = dict(width=15., height=7., total=.4, strength=3.)
    coarse = absorption_exact(5, **params)
    fine = absorption_exact(10, **params)
    np.testing.assert_allclose(fine.reshape(5, 2, 5, 2).mean((1, 3)), coarse, rtol=1e-12)
    rows = absorption_check(dict(load(), **params), (40,))['meshes']
    assert rows[0]['relative_l1'] < .04


@pytest.mark.parametrize('folded', [False, True])
def test_harmonics(folded):
    for row in scattering_check(load()['scatter'], folded):
        assert row['relative_linf'] < 1e-12
    for row in scattering_check([.1, 0., 0.], folded)[1:]:
        assert row['relative_linf'] is None and row['absolute_linf'] < 1e-14
