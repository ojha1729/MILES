"""Metabolite-KL association test: Python re-implementation of R's prop.test(x, n, alternative="greater").

For each metabolite: Group 1 = abundance above the q-th percentile. For KL = X:
x = (# Group 1 in KL X, # Group 1 in the rest), n = (size of KL X, size of the rest).
R's two-sample prop.test (correct = TRUE) uses a Yates-corrected chi-square; the one-sided p-value is
pnorm(z, lower.tail = FALSE) with z = sign(p1 - p2) * sqrt(statistic).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import univariate_classifier as uc

METAB_FILE = f"{uc.FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv"
KL_FILE = f"{uc.FOLDER}named_metab_fitting/df_confounders_merged.csv"


def prop_test_greater(x1, n1, x2, n2):
    """Vectorized R prop.test(c(x1, x2), c(n1, n2), alternative = "greater", correct = TRUE)$p.value."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    n1, n2 = float(n1), float(n2)
    p = (x1 + x2) / (n1 + n2)
    delta = x1 / n1 - x2 / n2
    yates = np.minimum(0.5, np.abs(delta) / (1 / n1 + 1 / n2))
    obs = np.stack([x1, n1 - x1, x2, n2 - x2])
    exp = np.stack([n1 * p, n1 * (1 - p), n2 * p, n2 * (1 - p)])
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = ((np.abs(obs - exp) - yates) ** 2 / exp).sum(axis=0)
        z = np.sign(delta) * np.sqrt(stat)
    return norm.sf(z)


def kl_pvalues(quantile=0.75, inclusive=False, metab=None, kl=None):
    """DataFrame (metabolites x [KL2, KL4]) of one-sided prop.test p-values, plus size of the high group."""
    metab = pd.read_csv(METAB_FILE) if metab is None else metab
    kl = pd.read_csv(KL_FILE)["KL score"].values if kl is None else kl
    M = metab.values
    thr = np.quantile(M, quantile, axis=0)
    high = (M >= thr) if inclusive else (M > thr)
    out = pd.DataFrame(index=metab.columns)
    out["n high"] = high.sum(axis=0)
    for k in (2, 4):
        g = kl == k
        out[f"KL{k}"] = prop_test_greater(high[g].sum(axis=0), g.sum(), high[~g].sum(axis=0), (~g).sum())
    return out
