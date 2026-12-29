"""Stability of the "sig" gene set selected inside each Random Forest iteration (metab_classifier_amd.py).

Replicates only the feature-selection step of the original pipeline (no RF needed):
for each cell type x metabolite, y = abundance > 75th percentile; for nrun in 0..99,
train_test_split(test_size=0.3, random_state=nrun), Welch t-test of every gene on the training set,
sig set = genes with p < 0.05. Split indices depend only on n and random_state, so they are identical
to the original runs.

Per (cell type, metabolite):
- selection frequency of every gene (0-100)
- Nogueira stability index Phi (JMLR 2018): 0 = random selection of the same size, 1 = identical sets
- mean pairwise Jaccard index
"""
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import train_test_split

import univariate_classifier as uc

N_RUNS, TEST_SIZE, P_SIG, QUANTILE, ACC_REPORTED = 100, 0.3, 0.05, 0.75, 0.65
OUT_DIR = "sig_stability"
METAB_FILE = f"{uc.FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv"


def nogueira(Z):
    """Z: runs x features boolean selection matrix."""
    M, d = Z.shape
    kbar = Z.sum(axis=1).mean()
    if kbar == 0 or kbar == d:
        return np.nan
    p = Z.mean(axis=0)
    s2 = M / (M - 1) * p * (1 - p)
    return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d))


def mean_jaccard(Z):
    Z = Z.astype(np.int32)
    inter = Z @ Z.T
    k = Z.sum(axis=1)
    union = k[:, None] + k[None, :] - inter
    iu = np.triu_indices(len(Z), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(inter[iu] / union[iu])


def select(X, y, train_sets):
    """Boolean runs x genes matrix of sig-set membership."""
    Z = np.zeros((len(train_sets), X.shape[1]), dtype=bool)
    for r, tr in enumerate(train_sets):
        Xt, yt = X[tr], y[tr]
        _, p = stats.ttest_ind(Xt[yt], Xt[~yt], axis=0, equal_var=False)
        Z[r] = p < P_SIG  # NaN p (constant gene) -> not selected, as in sort-then-filter original
    return Z


def worker(args):
    ct, cols = args
    X = pd.read_csv(f"{uc.FOLDER}batch_corrected/saturate_genes/scaled_data_{ct}.csv").values.astype(float)
    assert not (X == 0).any()  # original v*y / v!=0 grouping == boolean grouping when no exact zeros
    M = pd.read_csv(METAB_FILE).values.astype(float)
    n = X.shape[0]
    train_sets = [train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=r)[0] for r in range(N_RUNS)]
    freq, rows = [], []
    for m in cols:
        y = M[:, m] > np.quantile(M[:, m], QUANTILE)
        Z = select(X, y, train_sets)
        f = Z.sum(axis=0)
        freq.append(f.astype(np.uint8))
        sizes = Z.sum(axis=1)
        rows.append({"cell type": ct, "m": m,
                     "mean size": sizes.mean(), "sd size": sizes.std(ddof=1),
                     "Phi": nogueira(Z), "Jaccard": mean_jaccard(Z),
                     "genes ever selected": int((f > 0).sum()),
                     "genes in >=50% runs": int((f >= 50).sum()),
                     "genes in >=80% runs": int((f >= 80).sum())})
    return ct, cols, np.vstack(freq), rows


def reported_pairs(ids):
    """(cell type, metabolite ID) pairs with S6 accuracy >= 0.65, mapped by unique (name, formula)."""
    names = pd.read_csv(f"{uc.FOLDER}preprocessing_eda_files/metabolites/names_formula_df.csv")
    names.columns = ["metab", "formula", "name"]
    names["metab"] = names["metab"].str.replace("_", ".")
    names = names[names["metab"].isin(ids)]
    key = names.groupby(["name", "formula"])["metab"].agg(list)
    s6 = pd.read_excel("Additional file 2.xlsx", sheet_name="Table S6")
    pairs, ambiguous = set(), 0
    for _, r in s6.iterrows():
        cand = key.get((r["name"], r["formula"]), [])
        for ct in uc.CELL_TYPES:
            if r[ct] >= ACC_REPORTED:
                if len(cand) == 1:
                    pairs.add((ct, cand[0]))
                else:
                    ambiguous += 1
    return pairs, ambiguous, names.set_index("metab")["name"].to_dict()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    ids = pd.read_csv(METAB_FILE, nrows=0).columns
    jobs = [(ct, c) for ct in uc.CELL_TYPES for c in np.array_split(np.arange(len(ids)), 8)]
    with Pool(min(len(jobs), os.cpu_count())) as pool:
        results = pool.map(worker, jobs)

    rows, freq = [], {ct: [] for ct in uc.CELL_TYPES}
    for ct, cols, f, r in results:
        freq[ct].append((cols, f))
        rows += r
    for ct in uc.CELL_TYPES:
        order = np.concatenate([c for c, _ in freq[ct]])
        F = np.vstack([f for _, f in freq[ct]])[np.argsort(order)]
        genes = pd.read_csv(f"{uc.FOLDER}batch_corrected/saturate_genes/scaled_data_{ct}.csv", nrows=0).columns
        np.savez_compressed(f"{OUT_DIR}/selection_freq_{ct}.npz", freq=F, genes=np.array(genes), metabolites=np.array(ids))
        freq[ct] = F

    pairs, ambiguous, id2name = reported_pairs(ids)
    res = pd.DataFrame(rows)
    res.insert(2, "metabolite", ids[res["m"].values])
    res.insert(3, "name", res["metabolite"].map(id2name))
    res["reported (S6 acc>=0.65)"] = [(c, m) in pairs for c, m in zip(res["cell type"], res["metabolite"])]
    res = res.drop(columns="m").sort_values(["cell type", "metabolite"])
    res.to_csv(f"{OUT_DIR}/sig_set_stability_per_metabolite.csv", index=False)

    cols = ["mean size", "Phi", "Jaccard", "genes in >=50% runs", "genes in >=80% runs"]
    by_ct = res.groupby("cell type")[cols].median().loc[uc.CELL_TYPES]
    by_ct.to_csv(f"{OUT_DIR}/sig_set_stability_by_celltype.csv")
    rep = res[res["reported (S6 acc>=0.65)"]]

    # Histograms: selection frequency of genes selected at least once
    fig, axes = plt.subplots(3, 6, figsize=(24, 11), sharex=True)
    for ax, ct in zip(axes.flat, uc.CELL_TYPES):
        real = np.bincount(freq[ct].ravel(), minlength=N_RUNS + 1)[1:]
        ax.bar(np.arange(1, N_RUNS + 1), real / real.sum(), width=1, color="tab:blue", alpha=0.8)
        ax.set_yscale("log"); ax.set_title(ct)
    axes.flat[-1].axis("off")
    fig.supxlabel("Number of iterations (of 100) in which the gene is in the sig set")
    fig.supylabel("Fraction of (metabolite, gene) pairs selected at least once")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/selection_frequency_hist.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(res["Phi"].dropna(), bins=60, alpha=0.6, color="tab:blue", density=True, label="all metabolite-cell type pairs")
    ax.hist(rep["Phi"].dropna(), bins=30, alpha=0.7, color="tab:green", density=True, label="reported pairs (acc ≥ 0.65)")
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("Nogueira stability Φ of the sig set across 100 iterations"); ax.set_ylabel("Density")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT_DIR}/stability_phi_hist.png", dpi=200)

    pd.set_option("display.width", 200)
    print("Median per cell type over 1000 metabolites\n", by_ct.round(3), "\n")
    q = lambda s: f"{s.median():.3f} [IQR {s.quantile(.25):.3f}-{s.quantile(.75):.3f}]"
    print(f"All pairs (n={len(res)}): Phi {q(res['Phi'])} | Jaccard {q(res['Jaccard'])} | "
          f"mean sig-set size {res['mean size'].median():.0f}")
    print(f"Reported pairs (n={len(rep)}; {ambiguous} S6 entries skipped as ambiguous names): "
          f"Phi {q(rep['Phi'])} | Jaccard {q(rep['Jaccard'])} | mean sig-set size {rep['mean size'].median():.0f} | "
          f"genes in >=50% runs {rep['genes in >=50% runs'].median():.0f} | genes in >=80% runs {rep['genes in >=80% runs'].median():.0f}")
