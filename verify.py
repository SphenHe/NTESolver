"""直接求解非对称小算例的全角线性系统，检验离散实现而非网格精度。"""
import json
from pathlib import Path
import numpy as np
from sn import load, quadrature, solve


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


if __name__ == '__main__':
    text = json.dumps(direct_check(),indent=2)
    Path('results').mkdir(exist_ok=True)
    Path('results/validation.json').write_text(text)
    print(text)
