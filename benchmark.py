"""Linux single-core benchmark. Run each trial in a fresh warmed process."""
import json
import os
import platform
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import numba
from sn import load, solve


def trial(c, folded, folder):
    # Fork after warming Numba; peak RSS includes inherited runtime memory.
    path = folder / ('folded.npz' if folded else 'full.npz')
    pid = os.fork()
    if pid == 0:
        try:
            start = time.perf_counter()
            flux,_,stats = solve(c,80,folded)
            elapsed = time.perf_counter()-start
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            np.savez(path,flux=flux,seconds=elapsed,peak_MiB=rss,balance=stats['balance'])
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    if os.waitpid(pid,0)[1]:
        raise RuntimeError('Benchmark child failed')
    with np.load(path) as row:
        return row['flux'], {k:float(row[k]) for k in ('seconds','peak_MiB','balance')}


def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    c = load()
    solve(c,4)
    solve(c,4,True)
    rows = {'full':[], 'folded':[]}
    fields = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(3):
            for key in (list(rows) if i%2==0 else reversed(rows)):
                fields[key],row = trial(c,key=='folded',Path(tmp))
                rows[key].append(row)
            np.testing.assert_allclose(fields['full'],fields['folded'],rtol=1e-12)
    med = {k:statistics.median(r['seconds'] for r in v) for k,v in rows.items()}
    peak = {k: statistics.median(r['peak_MiB'] for r in v) for k, v in rows.items()}
    result = dict(runs=rows,median_s=med,median_peak_MiB=peak,speedup=med['full']/med['folded'],
                  relative_error=float(abs(fields['full']-fields['folded']).max()/fields['full'].max()),
                  python=platform.python_version(), numpy=np.__version__,numba=numba.__version__,
                  precision='float64', threads=1, tolerance=c['tolerance'],
                  jit='numba njit(cache=True), fastmath=False, parallel=False',
                  hardware=subprocess.check_output(['lscpu'],text=True),
                  ram_GiB=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30)
    Path('results').mkdir(exist_ok=True)
    Path('results/benchmark.json').write_text(json.dumps(result,indent=2))
    print(med,result['speedup'],result['relative_error'])


if __name__ == '__main__':
    main()
