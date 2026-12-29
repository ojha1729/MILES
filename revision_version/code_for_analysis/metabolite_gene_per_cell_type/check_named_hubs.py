"""Are the hub genes/metabolites named in the paper still hubs at other quantile splits?

Hub = top 100 genes (by # metabolites) / top 50 metabolites (by # genes) in a cell type, nominal p < 0.005.
Ties broken by name (stable sort), as in compare_quantiles_topk.py.
"""
from multiprocessing import Pool

import pandas as pd

import univariate_classifier as uc
from compare_quantiles_topk import degrees

QUANTILES = [0.60, 0.75, 0.80, 0.90]
N_GENES, N_METS = 100, 50

names = pd.read_csv(f"{uc.FOLDER}preprocessing_eda_files/metabolites/names_formula_df.csv")
names.columns = ["metab", "formula", "name"]
names["metab"] = names["metab"].str.replace("_", ".")
ID = dict(zip(names["name"], names["metab"]))  # name -> ID (exact names used below are unique)

# (item, cell type) claims from the paper; metabolites given as (label, ID)
TIED_GENES = [("TDO2", "Mature B"), ("SERPINE1", "MEGA"), ("GNG11", "cDC")]
PAN_GENES = ["SDC2", "BMP3", "ALPL", "TPSB2", "SULF1", "ALDH1A3"]
TIED_METS = [("FA(18:3)", "CD8 T cells"), ("FA(18:3)", "Naive CD4+ T")]
PAN_METS = ["SM(d42:2)"]


def ranked(deg):
    return deg.sort_index().sort_values(ascending=False, kind="stable")


def rank_of(deg, item):
    r = ranked(deg)
    return (r.index.get_loc(item) + 1, int(r[item])) if item in r.index else (None, 0)


if __name__ == "__main__":
    jobs = [(ct, q) for ct in uc.CELL_TYPES for q in QUANTILES]
    with Pool(len(jobs)) as pool:
        deg = {key: (g, m) for key, g, m in pool.map(degrees, jobs)}
    qcol = lambda q: f"q{round(q * 100)}"

    rows = []
    for kind, idx, n, claims in [("gene", 0, N_GENES, TIED_GENES), ("metabolite", 1, N_METS, TIED_METS)]:
        for item, ct in claims:
            key = item if kind == "gene" else ID[item]
            row = {"type": kind, "item": item, "cell type": ct}
            for q in QUANTILES:
                r, c = rank_of(deg[(ct, q)][idx], key)
                row[qcol(q)] = f"{r} ({c}){' HUB' if r and r <= n else ''}"
            rows.append(row)
    tied = pd.DataFrame(rows)

    rows = []
    for kind, idx, n, items in [("gene", 0, N_GENES, PAN_GENES), ("metabolite", 1, N_METS, PAN_METS)]:
        for item in items:
            key = item if kind == "gene" else ID[item]
            row = {"type": kind, "item": item}
            for q in QUANTILES:
                cts = [ct for ct in uc.CELL_TYPES if (rank_of(deg[(ct, q)][idx], key)[0] or 1e9) <= n]
                row[qcol(q)] = len(cts)
            rows.append(row)
    pan = pd.DataFrame(rows)

    tied.to_csv("named_hubs_quantile_celltype.csv", index=False)
    pan.to_csv("named_hubs_quantile_pan.csv", index=False)
    pd.set_option("display.width", 200)
    print("Cell-type-tied examples: rank (# associations) in that cell type; HUB = within top 100 genes / top 50 metabolites\n")
    print(tied.to_string(index=False), "\n")
    print("Pan-cell-type examples: # of 17 cell types in which it is a hub\n")
    print(pan.to_string(index=False))
