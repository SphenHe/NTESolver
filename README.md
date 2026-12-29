# NTESolver

Single-group neutron transport on 2-D Cartesian meshes: steady fixed sources, S₈ quadrature and P₂ scattering.

Requires Python 3.11+, NumPy, Numba, h5py and Matplotlib. Run commands from this directory.

```bash
python -m pip install -r requirements.txt
python main.py --config input/Stacey-9.12-2D.toml
```

## Fixed-source solver

`sn.py` builds the quadrature and scattering matrix and runs source iteration with first-order upwind sweeps. `postprocess.py` writes HDF5 and `plot_sn.py` plots scalar flux and convergence. Both methods use the same single-threaded solver.

Set top-level `method` or use `--method`:

| Method | Directions | Scattering kernel |
|---|---:|---|
| `full` (default) | 80 | All S₈ directions |
| `folded` | 40 | Average over opposite z cosines and double the paired weights |

`folded` requires reflection symmetry in the z direction. `--optimized` is an alias for `--method folded`.

```bash
python main.py --config input/Stacey-9.12-2D.toml --cells 80 --method full
python main.py --config input/Stacey-9.12-2D.toml --refine 2 --method folded
```

## 2-D rectangular source (Stacey 9.12)

The [default case](input/Stacey-9.12-2D.toml) uses a homogeneous, non-multiplying medium with vacuum boundaries and no spatial variation along z. To add a case, copy the TOML file and give it a unique `title`.

```toml
width = 100.0
height = 100.0
cells = 40
total = 0.25
scatter = [0.15, 0.01, 0.0025]
source_box = [0.0, 25.0, 25.0, 50.0]
strength = 1e14
tolerance = 1e-10
max_iterations = 200
```

- `width` and `height` are in cm. `cells` sets the count along each axis. Use either `--cells` to replace it or `--refine` to multiply it.
- `total` and the three scattering moments in `scatter` (orders 0, 1 and 2) are in cm⁻¹.
- `source_box` follows `[xmin, xmax, ymin, ymax]` in cm. Each cell receives `strength` (n cm⁻³ s⁻¹) times the fraction of its area inside the box.
- `tolerance` checks the maximum absolute change in angular flux divided by the maximum absolute new angular flux. `--circle` overrides `max_iterations`, not the tolerance.

## Output

Outputs go to `output/<title>_<cells>_<method>/` by default. HDF5 files are in `data/` and PNG figures in `figures/`. With `--output`, the figure goes beside the HDF5 file.

```bash
# Compute only
python main.py --cells 80 --output output/full80.h5 --skip-plot

# Plot from existing data
python main.py --output output/full80.h5 --skip-calc
```

HDF5 contents:

- `flux[y, x]`: cell-average scalar flux (n cm⁻² s⁻¹), starting at the lower left.
- `residual`: relative angular flux change at each iteration.
- Attributes include `negative_count`, `Q` (source), `A` (absorption), `L` (outgoing face leakage) and `balance` (relative imbalance). Rates are per unit z length.

## Verification

```bash
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python verify.py
```

`verify.py` writes `results/validation.json` without reading previous runs. Relative errors are fractions.

- `relative_error` compares the folded scalar flux with a direct solve for all 320 angular unknowns on an asymmetric 2 × 2 mesh.
- `absorption` compares cell averages with the analytical solution for a uniform source without scattering on 40², 80², 160² and 320² meshes. `relative_l1` uses the reference flux sum and `relative_linf` the reference peak. Both use fixed S₈ quadrature, so this checks spatial error only.
- `scattering` checks `Kf = Σsℓ f` for `1`, `μ` and `(3η² − 1)/2` with both methods. It reports Rayleigh quotients and maximum absolute residuals.

### Continuous-space Monte Carlo reference

The [C++17 reference](reference/continuum.cpp) samples continuous positions and directions for 20 million histories (seed `20261227`). It fixes the Stacey case independently of the TOML input.

```bash
mkdir -p output
g++ -O3 -std=c++17 reference/continuum.cpp -o output/continuum
./output/continuum
```

Each row gives the tally name, event count, estimate and standard error. For `40*m` cells per axis, compare the same physical regions on every mesh:

| Tally | HDF5 comparison |
|---|---|
| `leak` | Attribute `L` |
| `source` | `flux[10*m:20*m, :10*m].mean()` |
| `cell` | `flux[15*m:16*m, 5*m:6*m].mean()` |

The 40² case has a relative imbalance of 5.43 × 10⁻¹⁰ but overestimates leakage by 7.04% against this reference. The leakage discrepancy falls to 2.01% on the 320² mesh.

## Benchmark and full run (Linux)

```bash
python benchmark.py
bash reproduce.sh
```

`benchmark.py` uses one CPU core and writes `results/benchmark.json`. It warms up both methods and runs each three times in separate child processes. Timing excludes compilation, I/O and plotting. Peak RSS includes the runtime.

Example medians for 80 × 80 cells on an Intel Core i7-3720QM (Python 3.13.5, NumPy 2.5.5, Numba 0.68.1):

| Method | Iterations | Time (s) | Peak RSS (MiB) | Relative imbalance |
|---|---:|---:|---:|---:|
| `full` | 41 | 0.5016 | 92.05 | 3.43 × 10⁻¹⁰ |
| `folded` | 41 | 0.2137 | 87.78 | 3.43 × 10⁻¹⁰ |

The folded run was 2.35 times faster. The maximum absolute scalar flux difference divided by the full solution's peak was 9.72 × 10⁻¹⁶.

`reproduce.sh` requires Bash, `g++` with C++17 support and `lscpu`. It runs the tests, the 40² full, 80² full and folded, and 320² folded cases, verification, the benchmark and the Monte Carlo reference. Each run writes to a new `output/run.XXXXXXXX/results/` directory.
