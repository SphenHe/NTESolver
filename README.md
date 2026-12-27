# NTESolver

Python 3.11+ single-thread CPU solver for problem 4. From this directory with a virtual environment active:

```bash
python -m pip install -r requirements.txt
python main.py --config input/Stacey-9.12-2D.toml
python main.py --refine 2 --method folded --circle 200
python main.py --cells 80 --skip-plot
python main.py --skip-calc  # plot existing default result
python -m pytest -q
python verify.py
python benchmark.py  # Linux
```

The TOML specifies lengths in cm, cross sections in cm⁻¹, and source density in n cm⁻³ s⁻¹. `--cells N` uses N cells along each axis. The rectangular source uses exact cell overlap. Vacuum incoming faces, first-order upwind sweeps and P₂ scattering use all 80 S₈ directions by default. `--optimized` combines opposite z cosines, doubles weights and averages the scattering kernel over each pair. This requires z symmetry.

`--method full|folded` overrides TOML `method`; `--optimized` aliases `folded`. Use either `--refine` or `--cells`. The sweep reuses its inflow row, and source iteration alternates two angular buffers. One compiled pass reduces the change and peak norms without materializing a difference field.

`postprocess.run_case` writes `output/<title>_<cells>_<method>/data/` and `plot_sn.py` writes its sibling `figures/`. With `--output PATH.h5`, the PNG sits beside that file. HDF5 files are local outputs, not included in Git. Run `python main.py` before `python main.py --skip-calc` on a fresh checkout. `flux[y,x]` is cell-average scalar flux (n cm⁻² s⁻¹), ordered from the lower left. `residual` stores max absolute angular change divided by max absolute new angular flux. Attributes include negative angular count and Q, A, L per unit z length, with leakage integrated from outgoing faces. The PNG shows flux and convergence.

`verify.py` checks an asymmetric 2×2 case against a direct 320-unknown system, testing implementation rather than mesh accuracy. `benchmark.py` compares 80×80 fields, median times and process peak RSS for three runs per method after compilation, excluding I/O and plotting. `results/validation.json` and `results/benchmark.json` hold the measurements.
