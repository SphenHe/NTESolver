"""管理算例输出，保留原始配置和实际计算参数。"""
from pathlib import Path

import h5py


def run_case(case, source, refine=1, *, method=None, output=None, skip_calc=False):
    method = method or case.get('method', 'full')
    if method not in ('full', 'folded') or type(refine) is not int or refine < 1:
        raise ValueError('需要 full 或 folded 方法和正整数细化倍数')
    n = case['cells'] * refine
    if type(n) is not int or n < 1 or type(case['max_iterations']) is not int or case['max_iterations'] < 1:
        raise ValueError('网格数和迭代上限必须是正整数')
    name = f"{case.get('title', 'q4')}_{n}_{method}"
    if Path(name).name != name:
        raise ValueError('title 不能包含路径')
    path = Path(output) if output else Path('output') / name / 'data' / (name + '.h5')
    if skip_calc:
        return path, None

    from sn import solve
    flux, residual, stats = solve(case, n, method == 'folded')
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.attrs.update(stats)
        f.attrs.update(input_toml=source, method=method, width=case['width'], height=case['height'],
                       tolerance=case['tolerance'], max_iterations=case['max_iterations'],
                       flux_unit='n cm^-2 s^-1')
        f['flux'] = flux
        f['residual'] = residual
    return path, stats
