"""Checks that rf_pipeline.split_accuracy is bit-identical to the sklearn reference (rf_reference.one_split).
Usage: python rf_verify.py [n_splits=8]
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from multiprocessing import Pool
import numpy as np
import rf_pipeline as P
import rf_reference as R

CASES = [("ct", "NK", "metab", 5), ("ct", "NK", "metab", 400), ("ct", "MEGA", "metab", 17), ("ct", "Naive CD4+ T", "metab", 900),
         ("ct", "HSPC", "metab", 250), ("ct", "Macrophage", "metab", 3), ("ct", "pDC", "null", 7), ("ct", "CD14 Mono", "null", 63),
         ("bulk", None, "metab", 10), ("bulk", None, "metab", 700), ("prop", None, "metab", 10), ("prop", None, "metab", 333),
         ("conf", None, "metab", 10), ("conf", None, "metab", 333)]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def check(case):
    model, ct, ytype, j = case
    Xdf = R.load_X(model, ct)
    X64 = Xdf.values.astype(np.float64)
    X32 = np.ascontiguousarray(X64, dtype=np.float32)
    M = R.load_metab()
    y = R.label_from_metab(M.iloc[:, j].values) if ytype == "metab" else R.label_from_seed(j)
    assert y.sum() == 30
    splits = P.make_splits()
    sel, n_iter = model in ("ct", "bulk"), (10 if model in ("ct", "bulk") else 15)
    bad, tref, tnew = 0, 0.0, 0.0
    runs = list(range(0, 100, max(1, 100 // N)))[:N]
    for r in runs:
        t = time.perf_counter(); a = R.one_split(model, Xdf, y, r); tref += time.perf_counter() - t
        t = time.perf_counter(); b = P.split_accuracy(X64, X32, y, *splits[r], sel, n_iter); tnew += time.perf_counter() - t
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            bad += 1
            print("MISMATCH", case, r, a, b, flush=True)
    return case, len(runs), bad, tref / len(runs), tnew / len(runs)


if __name__ == "__main__":
    with Pool(min(len(CASES), len(os.sched_getaffinity(0)))) as pool:
        tot, bad = 0, 0
        for case, n, b, tr, tn in pool.imap(check, CASES):
            tot += n; bad += b
            print(f"{str(case):45s} splits={n} mismatches={b}  ref {tr:.3f}s/split  new {tn:.3f}s/split  (under {len(CASES)}-way load)", flush=True)
    print(f"TOTAL splits compared: {tot}, mismatches: {bad}")
