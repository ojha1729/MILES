"""Gene-metabolite association (Welch t-test) for one cell type at a given quantile split.

Usage: python univariate_classifier.py <cell_type_index 1-17> [quantile=0.75] [n_jobs=all cores]

For each metabolite, patients are split into high (> quantile) vs low groups, and every gene's
pseudo-bulk expression is compared between groups. The t-test is vectorized across genes, and
metabolites are processed in parallel chunks.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.stats.multitest as fdr

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MILES_data") + "/"
CELL_TYPES = ['Naive CD4+ T', 'CD8 T cells', 'CD16 Mono', 'Trans B cells', 'NK', 'Mature B',
              'CD14 Mono', 'Mono Progeni', 'Pre B', 'HSPC', 'Pro B', 'Plasma B', 'cDC', 'MEGA',
              'pDC', 'MSC', 'Macrophage']  # same order as bmac_meta_data['celltype'].unique()

_X = _M = None  # shared with worker processes


def _init(X, M):
    global _X, _M
    _X, _M = X, M


def _test_chunk(args):
    """Welch t-test of all genes for a chunk of metabolite columns."""
    cols, quantile = args
    stat, pval = [], []
    for m in cols:
        y = _M[:, m] > np.quantile(_M[:, m], quantile)
        # Original code dropped exact-zero values via v*y then v[v!=0]; replicate with NaN + omit.
        hi = np.where(_X[y] == 0, np.nan, _X[y])
        lo = np.where(_X[~y] == 0, np.nan, _X[~y])
        t, p = stats.ttest_ind(hi, lo, axis=0, equal_var=False, nan_policy="omit")
        stat.append(np.asarray(t))
        pval.append(np.asarray(p))
    return stat, pval


def run(ct, quantile=0.75, n_jobs=None):
    metab = pd.read_csv(f"{FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv")
    X = pd.read_csv(f"{FOLDER}batch_corrected/saturate_genes/scaled_data_{ct}.csv")
    Xv, Mv = X.values.astype(float), metab.values.astype(float)

    n_jobs = n_jobs or os.cpu_count()
    chunks = [(c, quantile) for c in np.array_split(np.arange(Mv.shape[1]), n_jobs * 4) if len(c)]
    with Pool(n_jobs, initializer=_init, initargs=(Xv, Mv)) as pool:
        results = pool.map(_test_chunk, chunks)  # preserves metabolite order

    stat = np.concatenate([s for r in results for s in r[0]])
    pval = np.concatenate([p for r in results for p in r[1]])

    # Same pair ordering as original: metabolite outer loop, gene inner loop.
    genes = np.tile(X.columns.values, Mv.shape[1])
    mets = np.repeat(metab.columns.values, Xv.shape[1])
    pval_adj = fdr.multipletests(pvals=pval, method="fdr_bh")[1]

    return pd.DataFrame({"pair": [f"{g}_{m}" for g, m in zip(genes, mets)], "stat": stat,
                         "pval_adj": pval_adj, "pval": pval, "gene": genes, "metabolite": mets})


def out_path(ct, quantile):
    tag = "" if quantile == 0.75 else "_q%d" % round(quantile * 100)
    return f"{FOLDER}named_metab_fitting/univariate_results/metab_binary_univariate_res_{ct}{tag}.csv"


if __name__ == "__main__":
    ct = CELL_TYPES[int(sys.argv[1]) - 1]
    quantile = float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else None
    path = out_path(ct, quantile)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    run(ct, quantile, n_jobs).to_csv(path)
