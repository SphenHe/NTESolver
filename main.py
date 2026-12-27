"""从 TOML 运行二维 S8 固定源算例。"""
import argparse
import json
import os
from pathlib import Path
import tomllib


def main():
    parser = argparse.ArgumentParser(description='二维 S8 固定源输运求解器')
    parser.add_argument('--config', type=Path, default=Path(__file__).parent / 'input/Stacey-9.12-2D.toml', help='配置文件路径')
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument('--cells', type=int, help='每个方向的网格数')
    mesh.add_argument('--refine', type=int, default=1, help='配置网格的细化倍数')
    parser.add_argument('--circle', type=int, help='最大源迭代次数')
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--method', choices=['full', 'folded'], help='全方向或合并正负 z 方向')
    method.add_argument('--optimized', dest='method', action='store_const', const='folded', help='等价于 --method folded')
    parser.add_argument('--output', type=Path, help='指定 HDF5 文件路径')
    parser.add_argument('--skip-plot', action='store_true', help='仅计算')
    parser.add_argument('--skip-calc', action='store_true', help='从已有 HDF5 绘图')
    args = parser.parse_args()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    from postprocess import run_case
    try:
        if args.skip_calc and args.output is not None:
            path = args.output
        else:
            source = args.config.read_text(encoding='utf-8')
            case = tomllib.loads(source)
            if args.cells is not None:
                case['cells'] = args.cells
            if args.circle is not None:
                case['max_iterations'] = args.circle
            path, stats = run_case(case, source, args.refine, method=args.method,
                                   output=args.output, skip_calc=args.skip_calc)
            if not args.skip_calc:
                print(json.dumps(stats, indent=2))
        if not path.is_file():
            raise FileNotFoundError(path)
        if not args.skip_plot:
            from plot_sn import plot
            figure = path.with_suffix('.png') if args.output else path.parents[1] / 'figures' / (path.stem + '.png')
            plot(path, figure)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
