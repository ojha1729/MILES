"""Load the saved Random Forest test accuracies (100 splits per model) and summarize them.

Models (all use the sig gene set / balanced accuracy):
- cell type transcriptome: classification_results_100_runs/saturated/scores_sig_genes_ct_<ct>_metab_set_1.pkl -> (1000, 100)
- bulk, cell-type proportion, confounders: classification_results_100_runs/bulk_ct_prop/*_metab_set_<k>.pkl, each 3 metabolites
  (chunk k holds metabolite columns 3k..3k+2 of named_metab_saturated_1000.csv)
Accuracy arrays are cached in rf_accuracies_cache.npz.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

import univariate_classifier as uc

BASE = f"{uc.FOLDER}named_metab_fitting/classification_results_100_runs/"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rf_accuracies_cache.npz")
METAB_FILE = f"{uc.FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv"


def _chunked(prefix, n=1000):
    out = np.full((n, 100), np.nan)
    for k in range(334):
        arr = np.array(pickle.load(open(f"{BASE}bulk_ct_prop/{prefix}_metab_set_{k}.pkl", "rb")))
        out[3 * k:3 * k + len(arr)] = arr
    return out


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["ct"], z["bulk"], z["prop"], z["conf"], z["ids"]
    ct = np.stack([np.array(pickle.load(open(f"{BASE}saturated/scores_sig_genes_ct_{c}_metab_set_1.pkl", "rb")))
                   for c in uc.CELL_TYPES])
    bulk, prop, conf = _chunked("scores_sig_genes"), _chunked("scores_ctprop"), _chunked("scores_confounders")
    ids = pd.read_csv(METAB_FILE, nrows=0).columns.values
    np.savez_compressed(CACHE, ct=ct, bulk=bulk, prop=prop, conf=conf, ids=ids)
    return ct, bulk, prop, conf, ids


def old_rule(a, z=1.96, n=100):
    """Reporting rule of the original manuscript, vectorized over the last axis.
    CI centered at the mean with sd = sqrt(m(1-m)); if its lower end is > 0.5 report the median of the top 20, else the mean."""
    m = a.mean(axis=-1)
    lower = m - z * np.sqrt(m * (1 - m)) / np.sqrt(n)
    top20 = np.median(np.sort(a, axis=-1)[..., -20:], axis=-1)
    return np.where(lower > 0.5, top20, m), m, top20, lower


if __name__ == "__main__":
    ct, bulk, prop, conf, ids = load()
    print("cell type", ct.shape, "| bulk", bulk.shape, "| prop", prop.shape, "| conf", conf.shape,
          "| NaN in chunked:", int(np.isnan(bulk).sum() + np.isnan(prop).sum() + np.isnan(conf).sum()))
