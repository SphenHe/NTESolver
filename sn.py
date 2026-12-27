"""二维单能 S8 固定源输运：真空入射、P₂ 散射和一阶迎风扫描。"""
import tomllib
from itertools import permutations, product
from pathlib import Path

import numpy as np
from numba import njit

DEFAULT = Path(__file__).parent / 'input/Stacey-9.12-2D.toml'


def load(path=DEFAULT):
    with open(path, 'rb') as stream:
        return tomllib.load(stream)


def quadrature(fold=False):
    """合并 ±ξ 时保留正半球，并将相应求积权重加倍。"""
    a = np.array([0., .2182178902359924, .5773502691896258,
                  .7867957924694431, .9511897312113419])
    directions, weights = [], []
    # 索引从 1 开始。三组不同排列共 3+6+1 个方向，再扩展到八个卦限。
    for triple, omega in [((1,1,4), .1209876543209877),
                          ((1,2,3), .0907407407407407),
                          ((2,2,2), .0925925925925926)]:
        for idx in sorted(set(permutations(triple))):
            for signs in product((-1,1), repeat=3):
                if fold and signs[2] < 0:
                    continue
                directions.append(a[list(idx)] * signs)
                # 附录的 ω 在单个卦限内求和为 1；完整和折叠求积均须满足 Σw = 4π。
                weights.append(omega * np.pi * (1 if fold else .5))
    return np.array(directions), np.array(weights)


def kernel(d, w, scatter, fold):
    """K[m, n] 表示入射方向 n 对出射方向 m 的贡献，已含入射求积权重。"""
    s0, s1, s2 = scatter
    xy = d[:, :2] @ d[:, :2].T
    zz = np.outer(d[:, 2], d[:, 2])
    # 对 ±ξ 入射方向取平均：一次项的 zz 抵消，二次项的 zz² 仍须保留。
    mu = xy if fold else xy + zz
    mu2 = xy**2 + zz**2 if fold else mu**2
    # P₂(t) = (3t²−1)/2；一维 w 沿矩阵列广播，不可再给散射源乘权重。
    return (s0 + 3*s1*mu + 2.5*s2*(3*mu2-1)) * w / (4*np.pi)


def source(c, n):
    """按网格与源区的实际重叠面积计算单元平均体源。"""
    x0, x1, y0, y1 = c['source_box']
    if not (n > 0 and 0 <= x0 < x1 <= c['width'] and 0 <= y0 < y1 <= c['height']
            and c['strength'] > 0 and 0 <= c['scatter'][0] < c['total']
            and 0 < c['tolerance'] < 1 and c['max_iterations'] > 0):
        raise ValueError('Invalid geometry, source, cross sections or iteration settings')

    def overlap(length, lo, hi):
        edges = np.linspace(0., length, n+1)
        return np.diff(edges.clip(lo, hi)) / (length/n)

    return c['strength'] * np.outer(overlap(c['height'], y0, y1), overlap(c['width'], x0, x1))


@njit(cache=True)
def sweep(rhs, d, w, dx, dy, total, n):
    """用单元角通量覆盖源项；一阶迎风的出射面值即单元值。"""
    leak = 0.
    top = np.empty(n)
    for m in range(len(w)):
        u, v = d[m, 0], d[m, 1]
        ax, ay = abs(u)/dx, abs(v)/dy
        denom = total + ax + ay
        # top 存上一行出射值，side 存同一行上游值；入射边界为真空。
        top.fill(0.)
        for j in range(n):
            y = j if v > 0 else n-1-j
            side = 0.
            for i in range(n):
                x = i if u > 0 else n-1-i
                k = y*n+x
                # 读取两个上游面后才能覆盖单元源；新值也作为下游两个面的入射值。
                side = (rhs[m, k] + ax*side + ay*top[x])/denom
                rhs[m, k] = side
                top[x] = side
            # 每行末端是 x 出射面，整次扫描结束后 top 才是 y 出射面。
            leak += w[m]*abs(u)*side*dy
        leak += w[m]*abs(v)*top.sum()*dx
    return leak


@njit(cache=True)
def _angular_change(new, old):
    """一次遍历求两个无穷范数，不分配与角通量等大的差值数组。"""
    change = peak = 0.
    for i in range(new.size):
        value = new.flat[i]
        change = np.maximum(change, abs(value - old.flat[i]))
        peak = np.maximum(peak, abs(value))
    return change / peak if peak > 0. else np.nan


def solve(c, cells=None, optimized=False):
    """返回标量通量场、相对角通量变化历史和单位 z 长度的平衡统计。"""
    n = c['cells'] if cells is None else cells
    q = source(c, n)
    dx, dy = c['width']/n, c['height']/n
    d, w = quadrature(optimized)
    scatter = kernel(d, w, c['scatter'], optimized)
    # 外源按单位立体角归一化。角通量数组按 [方向, y*n+x] 排列。
    external = q.ravel()/(4*np.pi)
    psi = np.zeros((len(w), n*n))
    new = np.empty_like(psi)
    residuals = []
    for _ in range(c['max_iterations']):
        # new 先存总源，再存新角通量；计算完残差后将旧解作为下一轮工作区。
        np.matmul(scatter, psi, out=new)
        new += external
        leak = sweep(new, d, w, dx, dy, c['total'], n)
        error = _angular_change(new, psi)
        if not np.isfinite(error):
            raise FloatingPointError('Nonfinite iteration')
        residuals.append(float(error))
        psi, new = new, psi
        if error < c['tolerance']:
            break
    else:
        raise RuntimeError('Angular flux did not converge')
    phi = (w @ psi).reshape(n, n)
    Q = float(q.sum()*dx*dy)
    # 全角积分后仅零阶散射矩保留；Q、A、L 都按单位 z 长度计算。
    A = float((c['total']-c['scatter'][0])*phi.sum()*dx*dy)
    stats = dict(cells=n, directions=len(w), iterations=len(residuals), residual=residuals[-1],
                 minimum_angular=float(psi.min()), negative_count=int((psi<0).sum()),
                 Q=Q, A=A, L=leak, balance=abs(Q-A-leak)/Q, peak_flux=float(phi.max()))
    return phi, np.array(residuals), stats
