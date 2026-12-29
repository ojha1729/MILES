"""Hub genes / hub metabolites under FDR-adjusted threshold vs nominal threshold (75th-percentile results).

Baseline: nominal p < 0.005. Alternative: BH-adjusted p < 0.1 (pval_adj from the same run).
Hubs per cell type: top 100 genes by # associated metabolites, top 50 metabolites by # associated genes
(metabolites counted by ID; ties broken by name as in compare_quantiles_topk.top).
Outputs: supplementary_tables/Table_S_FDR_hub_overlap.xlsx, figure_related_revisions/fdr_hub_overlap.png
"""
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import univariate_classifier as uc
from compare_quantiles_topk import top

P_NOM, Q_ADJ, N_G, N_M = 0.005, 0.1, 100, 50
EXAMPLES = [("gene", "TDO2", "Mature B"), ("gene", "SERPINE1", "MEGA"), ("gene", "GNG11", "cDC"),
            ("metabolite", "r.neg.31", "CD8 T cells"), ("metabolite", "r.neg.31", "Naive CD4+ T")]


def degrees_pair(ct):
    d = pd.read_csv(uc.out_path(ct, 0.75), usecols=["gene", "metabolite", "pval", "pval_adj"])
    all_g, all_m = d["gene"].unique(), d["metabolite"].unique()
    out = []
    for s in (d[d["pval"] < P_NOM], d[d["pval_adj"] < Q_ADJ]):
        out.append((s.groupby("gene")["metabolite"].nunique().reindex(all_g, fill_value=0),
                    s.groupby("metabolite")["gene"].nunique().reindex(all_m, fill_value=0), len(s)))
    return ct, out


def rank_of(deg, name):
    o = deg.sort_index().sort_values(ascending=False, kind="stable")
    return (int(o.index.get_loc(name)) + 1, int(o[name])) if name in o.index and o[name] > 0 else (None, 0)


if __name__ == "__main__":
    with Pool(len(uc.CELL_TYPES)) as pool:
        res = dict(pool.map(degrees_pair, uc.CELL_TYPES))

    rows = []
    for ct in uc.CELL_TYPES:
        (bg, bm, bn), (ag, am, an) = res[ct]
        rows.append({"Cell type": ct, "Significant pairs, nominal p < 0.005": bn, "Significant pairs, adjusted p < 0.1": an,
                     "Hub genes retained (% of top 100)": 100 * len(top(bg, N_G) & top(ag, N_G)) / N_G,
                     "Hub metabolites retained (% of top 50)": 100 * len(top(bm, N_M) & top(am, N_M)) / N_M,
                     "Spearman rho, gene degree": spearmanr(bg, ag).statistic,
                     "Spearman rho, metabolite degree": spearmanr(bm, am).statistic})
    tbl = pd.DataFrame(rows).set_index("Cell type")
    summ = tbl.median().to_frame("Median across cell types").T
    full = pd.concat([tbl, summ])
    full.iloc[:, 2:4] = full.iloc[:, 2:4].round(1)
    full.iloc[:, 4:] = full.iloc[:, 4:].round(3)
    full.iloc[:, :2] = full.iloc[:, :2].round(0)

    ex = []
    for kind, name, ct in EXAMPLES:
        (bg, bm, _), (ag, am, _) = res[ct]
        b, a = (bg, ag) if kind == "gene" else (bm, am)
        (rb, cb), (ra, ca) = rank_of(b, name), rank_of(a, name)
        n = N_G if kind == "gene" else N_M
        ex.append({"Item": "FA(18:3) (r.neg.31)" if name == "r.neg.31" else name, "Type": kind, "Cell type": ct,
                   "Rank, nominal": rb, "Associations, nominal": cb, "Hub, nominal": "Yes" if rb and rb <= n else "No",
                   "Rank, adjusted": ra, "Associations, adjusted": ca, "Hub, adjusted": "Yes" if ra and ra <= n else "No"})
    ex = pd.DataFrame(ex)

    path = "supplementary_tables/Table_S_FDR_hub_overlap.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        full.to_excel(w, sheet_name="Hub overlap", startrow=2)
        w.sheets["Hub overlap"].cell(row=1, column=1, value="Supplementary Table [X]. Hub genes and hub metabolites defined with adjusted p-value < 0.1 compared with nominal p-value < 0.005.")
        ex.to_excel(w, sheet_name="Highlighted hubs", startrow=2, index=False)
        w.sheets["Highlighted hubs"].cell(row=1, column=1, value="Supplementary Table [X] (continued). Rank (number of associations) of hubs highlighted in the manuscript.")

    # Figure: (a) hub retention per cell type, (b) significant pairs nominal vs adjusted
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    x, w_ = np.arange(len(tbl)), 0.4
    ax = axes[0]
    ax.bar(x - w_ / 2, tbl["Hub genes retained (% of top 100)"], w_, label="Hub genes (top 100)", color="tab:blue")
    ax.bar(x + w_ / 2, tbl["Hub metabolites retained (% of top 50)"], w_, label="Hub metabolites (top 50)", color="tab:orange")
    for v, c in [(tbl["Hub genes retained (% of top 100)"].median(), "tab:blue"),
                 (tbl["Hub metabolites retained (% of top 50)"].median(), "tab:orange")]:
        ax.axhline(v, color=c, ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(tbl.index, rotation=60, ha="right"); ax.set_ylim(0, 112)
    ax.set_ylabel("Hubs retained with adjusted p < 0.1 (%)"); ax.set_title("a  Overlap with nominal-p hubs (dashed: median)")
    ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    ax = axes[1]
    ax.bar(x - w_ / 2, tbl["Significant pairs, nominal p < 0.005"], w_, label="nominal p < 0.005", color="tab:gray")
    ax.bar(x + w_ / 2, tbl["Significant pairs, adjusted p < 0.1"], w_, label="adjusted p < 0.1", color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels(tbl.index, rotation=60, ha="right")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
    ax.set_ylabel("Significant gene-metabolite pairs"); ax.set_title("b  Pairs passing each threshold"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figure_related_revisions/fdr_hub_overlap.png", dpi=200)

    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(full.to_string()); print(); print(ex.to_string(index=False))
