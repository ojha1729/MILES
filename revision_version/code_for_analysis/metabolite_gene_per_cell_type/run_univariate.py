"""Run the univariate gene-metabolite analysis for every cell type x quantile (replaces univariate_runs.SLURM).

Usage: python run_univariate.py [n_jobs]
Each run parallelizes across metabolites internally; runs execute one after another.
Existing outputs are skipped, so the script can be re-run after an interruption.
"""
import os
import sys
import time
import warnings

import univariate_classifier as uc

QUANTILES = [0.50, 0.60, 0.75, 0.80, 0.90]

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # near-constant genes; same as original
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for q in QUANTILES:
        for ct in uc.CELL_TYPES:
            path = uc.out_path(ct, q)
            if os.path.exists(path):
                print(f"skip  q={q:.2f} {ct}", flush=True)
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            t0 = time.time()
            uc.run(ct, q, n_jobs).to_csv(path)
            print(f"done  q={q:.2f} {ct}  ({time.time() - t0:.0f}s)", flush=True)
