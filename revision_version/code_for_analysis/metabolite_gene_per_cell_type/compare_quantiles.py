"""Overlap of hub genes / hub metabolites across quantile splits, relative to the 0.75 baseline.

Hubs per cell type (nominal p < 0.005): top 100 genes by # associated metabolites,
top 50 metabolites by # associated genes. Overlap % = |baseline ∩ other| / |baseline| * 100.
"""
import pandas as pd

import univariate_classifier as uc

P_THRESH, N_GENES, N_METS = 0.005, 100, 50
QUANTILES = [0.50, 0.60, 0.80, 0.90]


def hubs(ct, q):
    d = pd.read_csv(uc.out_path(ct, q), usecols=["gene", "metabolite", "pval"])
    d = d[d["pval"] < P_THRESH]
    genes = d.groupby("gene")["metabolite"].nunique().sort_values(ascending=False).head(N_GENES)
    mets = d.groupby("metabolite")["gene"].nunique().sort_values(ascending=False).head(N_METS)
    return set(genes.index), set(mets.index)


def pct(a, b):
    return round(100 * len(a & b) / len(a), 1) if a else float("nan")


if __name__ == "__main__":
    cols = [f"q{round(q * 100)}" for q in QUANTILES]
    gene_tbl = pd.DataFrame(index=uc.CELL_TYPES, columns=cols, dtype=float)
    met_tbl = gene_tbl.copy()
    for ct in uc.CELL_TYPES:
        base_g, base_m = hubs(ct, 0.75)
        for q, col in zip(QUANTILES, cols):
            g, m = hubs(ct, q)
            gene_tbl.loc[ct, col], met_tbl.loc[ct, col] = pct(base_g, g), pct(base_m, m)

    gene_tbl.to_csv("quantile_overlap_hub_genes.csv")
    met_tbl.to_csv("quantile_overlap_hub_metabolites.csv")
    print("Hub genes: % overlap with q75 baseline\n", gene_tbl, "\n")
    print("Hub metabolites: % overlap with q75 baseline\n", met_tbl, "\n")
    print("Median across cell types\n", pd.DataFrame({"genes": gene_tbl.median(), "metabolites": met_tbl.median()}))
