"""Quantile robustness of hubs: top-k overlap and Spearman correlation of hub degree vs the 0.75 baseline.

Degree = number of associated partners at nominal p < 0.005 (genes: # metabolites; metabolites: # genes),
computed over all genes/metabolites tested (0 if no associations).
- Top-k overlap (k = 10, 25, 50): |top-k(q75) ∩ top-k(q)| / k * 100.
- Spearman: rank correlation of the full degree vectors between q75 and q.
"""
from multiprocessing import Pool

import pandas as pd
from scipy.stats import spearmanr

import univariate_classifier as uc

P_THRESH = 0.005
BASE, QUANTILES, KS = 0.75, [0.50, 0.60, 0.80, 0.90], [10, 25, 50]


def degrees(args):
    ct, q = args
    d = pd.read_csv(uc.out_path(ct, q), usecols=["gene", "metabolite", "pval"])
    all_g, all_m = d["gene"].unique(), d["metabolite"].unique()
    s = d[d["pval"] < P_THRESH]
    g = s.groupby("gene")["metabolite"].nunique().reindex(all_g, fill_value=0)
    m = s.groupby("metabolite")["gene"].nunique().reindex(all_m, fill_value=0)
    return (ct, q), g, m


def top(deg, k):
    # stable sort by degree, ties broken by name, so results are deterministic
    return set(deg.sort_index().sort_values(ascending=False, kind="stable").head(k).index)


if __name__ == "__main__":
    jobs = [(ct, q) for ct in uc.CELL_TYPES for q in [BASE] + QUANTILES]
    with Pool(len(jobs)) as pool:
        deg = {key: (g, m) for key, g, m in pool.map(degrees, jobs)}

    qcols = [f"q{round(q * 100)}" for q in QUANTILES]
    out = {}
    for kind, idx in [("genes", 0), ("metabolites", 1)]:
        topk = pd.DataFrame(index=uc.CELL_TYPES,
                            columns=pd.MultiIndex.from_product([KS, qcols], names=["top_k", "quantile"]), dtype=float)
        rho = pd.DataFrame(index=uc.CELL_TYPES, columns=qcols, dtype=float)
        for ct in uc.CELL_TYPES:
            base = deg[(ct, BASE)][idx]
            for q, col in zip(QUANTILES, qcols):
                other = deg[(ct, q)][idx].reindex(base.index, fill_value=0)
                rho.loc[ct, col] = round(spearmanr(base, other).statistic, 3)
                for k in KS:
                    topk.loc[ct, (k, col)] = round(100 * len(top(base, k) & top(other, k)) / k, 1)
        topk.to_csv(f"quantile_topk_overlap_{kind}.csv")
        rho.to_csv(f"quantile_spearman_{kind}.csv")
        out[kind] = (topk, rho)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    for kind, (topk, rho) in out.items():
        print(f"===== {kind.upper()} =====")
        print("Top-k overlap (%) with q75\n", topk, "\n")
        print("Spearman rho of degree vs q75\n", rho, "\n")
        summ = pd.concat({"median": topk.median(), "min": topk.min(), "max": topk.max()}, axis=1).unstack(0)
        print("Top-k overlap summary across cell types\n", summ, "\n")
        print("Spearman summary\n", pd.DataFrame({"median": rho.median(), "min": rho.min(), "max": rho.max()}), "\n")
