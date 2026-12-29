"""独立直接解、纯吸收特征线解析解和散射算子特征函数检验。"""
import json
from itertools import product
from pathlib import Path

import numpy as np
from sn import kernel, load, quadrature, solve


def direct_check():
    c = dict(load(),width=12.,height=8.,source_box=[0.,6.,4.,8.])
    d,w = quadrature()
    # 参考解仅共享 S8 求积；独立组装输运和散射项，不复用扫描或散射核。
    # 每个单元连续存放 80 个方向，左上角源区对应编号 2，即下标 160:240。
    matrix = np.zeros((320,320))
    rhs = np.zeros(320)
    rhs[160:240] = c['strength']/(4*np.pi)
    for cell in range(4):
        y,x = divmod(cell,2)
        for m,(u,v,z) in enumerate(d):
            row = cell*80+m
            matrix[row,row] = c['total'] + abs(u)/6 + abs(v)/4
            # 单元编号为 2*y+x。仅当上游在域内时，用异或翻转对应坐标位。
            if (x == 1) == (u > 0):
                matrix[row,(cell^1)*80+m] = -abs(u)/6
            if (y == 1) == (v > 0):
                matrix[row,(cell^2)*80+m] = -abs(v)/4
            cosine = d @ np.array([u,v,z])
            phase = np.polynomial.legendre.legval(cosine,np.array(c['scatter'])*[1,3,5])
            matrix[row,cell*80:(cell+1)*80] -= phase*w/(4*np.pi)
    ref = (np.linalg.solve(matrix,rhs).reshape(4,80) @ w).reshape(2,2)
    # 用全方向直接解检验折叠方向的源迭代结果。
    actual = solve(c,2,True)[0]
    return dict(reference=ref.tolist(),computed=actual.tolist(),
                relative_error=float(np.max(abs(actual-ref))/ref.max()))


def absorption_exact(n, width, height, total, strength):
    """全域均匀源、纯吸收、真空入射：固定 S8 下的连续空间单元平均通量。"""
    dx, dy = width/n, height/n
    x = np.arange(n+1)[None, :]*dx
    y = np.arange(n+1)[:, None]*dy
    field = np.zeros((n, n))
    # 按附录的等间距方向余弦平方独立构造第一卦限，不调用求解器求积函数。
    for i, j, k in product(range(4), repeat=3):
        if i+j+k != 3:
            continue
        weight = {1: 5/54, 2: 49/540, 3: 49/405}[max(i, j, k)]
        a, b = np.sqrt((1+6*np.array([i, j]))/21)
        # 对 [0,x]×[0,y] 先积空间：沿特征线回溯 t 后仍在域内的面积为
        # (x-at)(y-bt)，直至 t=T。Im 是 t^m exp(-Σt·t) 在 0 到 T 上的积分。
        T = np.minimum(x/a, y/b)
        e = np.exp(-total*T)
        I0 = -np.expm1(-total*T)/total
        I1 = (I0-T*e)/total
        I2 = (2*I1-T*T*e)/total
        cumulative = x*y*I0 - (a*y+b*x)*I1 + a*b*I2
        cell = np.diff(np.diff(cumulative, axis=0), axis=1)/(dx*dy)
        # ±ξ 对相同的平面方向贡献相等；镜像补齐另外三个入射角点。
        field += weight*(cell + cell[::-1] + cell[:, ::-1] + cell[::-1, ::-1])/4
    return strength*field


def absorption_check(case, meshes=(40, 80, 160, 320)):
    params = {key: case[key] for key in ('width', 'height', 'total', 'strength')}
    pure = dict(case, source_box=[0., case['width'], 0., case['height']], scatter=[0.]*3)
    rows = []
    for n in meshes:
        ref = absorption_exact(n, **params)
        flux = solve(pure, n, True)[0]
        error = np.abs(flux-ref)
        rows.append(dict(cells=n, corner_reference=float(ref[0, 0]), corner_computed=float(flux[0, 0]),
                         relative_l1=float(error.sum()/ref.sum()), relative_linf=float(error.max()/ref.max())))
    return dict(**params, method='folded', meshes=rows)


def scattering_check(scatter, folded):
    """每阶选一个关于 ξ 偶对称的球谐函数，使全角与折叠算子都可检验。"""
    d, w = quadrature(folded)
    K = kernel(d, w, scatter, folded)
    rows = []
    for ell, f in enumerate((np.ones(len(w)), d[:, 0], (3*d[:, 1]**2-1)/2)):
        exact = scatter[ell]*f
        actual = K @ f
        error = np.max(abs(actual-exact))
        scale = np.max(abs(exact))
        rows.append(dict(ell=ell, reference=scatter[ell], computed=float((f @ actual)/(f @ f)),
                         absolute_linf=float(error), relative_linf=float(error/scale) if scale else None))
    return rows


if __name__ == '__main__':
    case = load()
    result = direct_check()
    result['absorption'] = absorption_check(case)
    result['scattering'] = {name: scattering_check(case['scatter'], folded)
                            for name, folded in [('full', False), ('folded', True)]}
    text = json.dumps(result, indent=2, allow_nan=False)
    Path('results').mkdir(exist_ok=True)
    Path('results/validation.json').write_text(text)
    print(text)
