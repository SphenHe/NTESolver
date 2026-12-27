import numpy as np
import pytest
from sn import _angular_change, load, quadrature, solve, source


def test_angular_change():
    new = np.array([[1., -8.], [2., 0.]])
    old = np.array([[0., -7.], [5., 0.]])
    assert _angular_change(new, old) == np.max(abs(new-old)) / np.max(abs(new))
    new[0, 0] = np.nan
    assert np.isnan(_angular_change(new, old))


@pytest.mark.parametrize('folded', [False, True])
def test_source_only_converges_on_second_sweep(folded):
    # 无散射时第二轮必须覆盖第一轮用过的缓冲区，且角通量完全不变。
    case = dict(load(), scatter=[0., 0., 0.])
    flux, history, stats = solve(case, 7, folded)
    np.testing.assert_array_equal(history, [1., 0.])
    assert flux.max() > 0 and stats['balance'] < 1e-14


def test_s8():
    d,w = quadrature()
    assert len(np.unique(d,axis=0)) == 80
    np.testing.assert_allclose(np.linalg.norm(d,axis=1),1)
    np.testing.assert_allclose(w.sum(),4*np.pi)
    np.testing.assert_allclose(w @ d**4,4*np.pi/5)


def test_source_overlap():
    c = load()
    q = source(c,13)
    np.testing.assert_allclose(q.mean()*1e4,6.25e16)
    assert np.all(q[:3] == 0)


def test_symmetry_and_balance():
    c = load()
    full,_,a = solve(c,12)
    folded,_,b = solve(c,12,True)
    np.testing.assert_allclose(full,folded,rtol=1e-12)
    for stats in (a,b):
        assert stats['balance'] < 1e-9
        assert stats['negative_count'] == 0


def test_failed_iteration():
    with pytest.raises(RuntimeError):
        solve(dict(load(),max_iterations=1),4)


def test_direct_system():
    from verify import direct_check
    assert direct_check()['relative_error'] < 1e-9
