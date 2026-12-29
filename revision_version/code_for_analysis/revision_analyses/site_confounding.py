"""Quantify the collection-site effect on pseudo-bulk transcriptomes (per cell type + concatenated).

Inputs match the UMAP code (figure1.Rmd): transformed_data/scaled_data_<ct>.csv, and the
concatenation of all 17 matrices for the combined profile. Site labels from named_df_confounders_1000.csv
(same patient row order).

1. PERMANOVA (Euclidean distance, 9999 permutations; equivalent to vegan::adonis2(dist ~ site, method="euclidean")):
   R2 = share of total variance explained by site, with permutation p-value.
2. PC regression (kBET-style): regress each of the top N_PCS PCs on site (one-hot, OLS).
   Reports the variance-weighted R2 across the top PCs, the share of total variance attributable
   to site through those PCs, and how many PCs are significantly associated with site.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy import stats

import univariate_classifier as uc

FOLDER = uc.FOLDER + "batch_corrected/transformed_data/"
N_PERM, N_PCS, ALPHA, SEED = 9999, 10, 0.05, 1234


def permanova(X, groups, n_perm=N_PERM, seed=SEED):
    """Pseudo-F and R2 on Euclidean distances via the Gower-centred matrix."""
    Xc = X - X.mean(axis=0)
    G = Xc @ Xc.T                      # Gower-centred inner-product matrix
    ss_total = np.trace(G)
    codes = pd.factorize(groups)[0]
    n, k = len(codes), codes.max() + 1

    def ss_between(c):
        H = np.zeros((n, k)); H[np.arange(n), c] = 1
        H = H / np.sqrt(H.sum(axis=0))   # projection onto group means
        return np.sum((H.T @ Xc) ** 2)

    def pseudo_f(ssb):
        return (ssb / (k - 1)) / ((ss_total - ssb) / (n - k))

    ssb = ss_between(codes)
    f_obs = pseudo_f(ssb)
    rng = np.random.default_rng(seed)
    f_perm = np.array([pseudo_f(ss_between(rng.permutation(codes))) for _ in range(n_perm)])
    p = (np.sum(f_perm >= f_obs) + 1) / (n_perm + 1)
    return ssb / ss_total, f_obs, p


def pc_regression(X, groups, n_pcs=N_PCS):
    pca = PCA(n_components=n_pcs, random_state=SEED).fit(X)
    pcs, var = pca.transform(X), pca.explained_variance_ratio_
    D = pd.get_dummies(pd.Series(groups).astype(str), drop_first=True).values.astype(float)
    D = np.column_stack([np.ones(len(D)), D])
    n, k = D.shape
    r2, pvals = [], []
    for j in range(n_pcs):
        y = pcs[:, j]
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        ss_res = np.sum((y - D @ beta) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
        r = 1 - ss_res / ss_tot
        f = (r / (k - 1)) / ((1 - r) / (n - k))
        r2.append(r); pvals.append(stats.f.sf(f, k - 1, n - k))
    r2, pvals = np.array(r2), np.array(pvals)
    return {
        "PCR weighted R2 (top PCs)": np.sum(var * r2) / np.sum(var),
        "PCR % total var explained by site": 100 * np.sum(var * r2),
        "Top PCs % total var": 100 * var.sum(),
        f"# PCs assoc. with site (p<{ALPHA})": int(np.sum(pvals < ALPHA)),
        "Max PC R2": r2.max(),
        "PC with max R2": int(np.argmax(r2)) + 1,
    }


def load(ct):
    X = pd.read_csv(f"{FOLDER}scaled_data_{ct}.csv")
    return X.dropna(axis=1).values.astype(float)  # drop any constant (NaN after scaling) genes


if __name__ == "__main__":
    site = pd.read_csv(f"{FOLDER}named_df_confounders_1000.csv")["site"].values
    mats = {ct: load(ct) for ct in uc.CELL_TYPES}
    mats["Combined (concatenated)"] = np.hstack(list(mats.values()))
    mats["Bulk"] = pd.read_csv(f"{FOLDER}bulk_scaled.csv").dropna(axis=1).values.astype(float)

    rows = []
    for name, X in mats.items():
        assert X.shape[0] == len(site)
        r2, f, p = permanova(X, site)
        rows.append({"Profile": name, "n genes": X.shape[1], "PERMANOVA R2": r2,
                     "PERMANOVA pseudo-F": f, "PERMANOVA p": p, **pc_regression(X, site)})
        print(f"done {name}", flush=True)

    res = pd.DataFrame(rows).set_index("Profile")
    res.to_csv("site_confounding_results.csv")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(res.round(4))
