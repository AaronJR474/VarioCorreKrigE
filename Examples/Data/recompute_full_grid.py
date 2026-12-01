"""Rebuild all full-grid VarioCorreKrigE tutorial predictions from package functions.

Usage from the notebook directory:
    python Data/recompute_full_grid.py

This produces Data/vck_public_full_10000.npz, using the installed package in the
notebook directory. No source-reference values are used in the predictions.
Source arrays are only checked after prediction. Each method is calculated in
1,000-target batches to bound runtime and permit a fresh process per batch.
"""
from pathlib import Path
import os, subprocess, sys
import numpy as np

root = Path(__file__).resolve().parent
worker = root / 'build_one_field.py'
methods = ['SK','OK','SCK_LMC','OCK_LMC','SCCK_MM1','SCCK_MM2',
           'ICCK_MM1','ICCK_MM2','SCK_LMC_source_neighbours',
           'SCCK_MM1_source','SCCK_MM2_source','ICCK_MM1_source','ICCK_MM2_source']
result = {}
env = dict(os.environ)
env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
for method in methods:
    # Small (64-site) SK/OK can use their complete global neighbourhood.
    intervals = [(0,10000)] if method in ('SK','OK') else [
        (i,i+1000) for i in range(0,10000,1000)]
    parts = []
    for a,b in intervals:
        path = root / f'public_{method}_{a:05d}_{b:05d}.npy'
        subprocess.run([sys.executable, str(worker), method,
                        '--start', str(a), '--end', str(b)],
                       check=True, cwd=str(root.parent), env=env)
        parts.append(np.load(path))
        path.unlink()
    result[method] = np.concatenate(parts)
    assert result[method].shape==(10000,) and np.isfinite(result[method]).all()
    print('Completed', method, flush=True)

ref=np.load(root/'full_reference_10000.npz')
matched={'SCK_LMC_source_neighbours':'FullSCK',
         'SCCK_MM1_source':'SCCK_MM1', 'SCCK_MM2_source':'SCCK_MM2',
         'ICCK_MM1_source':'ICCK_MM1', 'ICCK_MM2_source':'ICCK_MM2'}
for name,key in matched.items():
    err = float(np.max(np.abs(result[name]-ref[key])))
    print(f'{name}: source comparison {err:.3e}',flush=True)
    if err>1e-11:raise RuntimeError(f'Source regression failed: {name}')

np.savez_compressed(root/'vck_public_full_10000.npz',**result)
print('Wrote', root/'vck_public_full_10000.npz', flush=True)
