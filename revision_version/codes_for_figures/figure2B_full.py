"""Figure 2B-style panels: gene-metabolite dot plot with marginal degree bars, per cell type.

Main panel: dot for each significant (gene, metabolite) pair (nominal p < 0.005), genes on x ordered by
decreasing degree (left = high), metabolites on y ordered by decreasing degree (bottom = high), restricted
to the top 1200 genes and top 600 metabolites, as in the original figure2.Rmd.
Top marginal: gene degree (# associated metabolites). Right marginal: metabolite degree (# associated genes).
Dashed red lines mark the top-5% hub boundaries. Hub pairs drawn with larger dots.
Degrees/pairs from local 75th-percentile results (= Table S1A).

Rendered for: Macrophage (labeled + unlabeled), MEGA, CD14 Mono, Mature B (unlabeled only).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

import univariate_classifier as uc

OUTDIR = "/home/oabhi/Miscc/BMC Biology Review/figure_related_revisions/"
N_GENE, N_MET = 1200, 600
BLUE = "#00008B"


def make_panel(ct, labeled=False):
    d = pd.read_csv(uc.out_path(ct, 0.75), usecols=["gene", "metabolite", "pval"])
    s = d[d["pval"] < 0.005]
    gdeg = s.groupby("gene")["metabolite"].nunique().sort_values(ascending=False)
    mdeg = s.groupby("metabolite")["gene"].nunique().sort_values(ascending=False)
    gene_hub = int((gdeg.values >= np.quantile(gdeg.values, 0.95)).sum())
    met_hub = int((mdeg.values >= np.quantile(mdeg.values, 0.95)).sum())

    genes = list(gdeg.index[:N_GENE]); mets = list(mdeg.index[:N_MET])
    gx = {g: i + 1 for i, g in enumerate(genes)}
    my = {m: i + 1 for i, m in enumerate(mets)}
    hub_genes = set(gdeg.index[:gene_hub]); hub_mets = set(mdeg.index[:met_hub])
    sub = s[s["gene"].isin(gx) & s["metabolite"].isin(my)].copy()
    xs = sub["gene"].map(gx).values
    ys = sub["metabolite"].map(my).values
    sizes = np.where(sub["gene"].isin(hub_genes).values | sub["metabolite"].isin(hub_mets).values, 1.2, 0.5)
    gy = gdeg[genes].values
    mx = mdeg[mets].values

    fig = plt.figure(figsize=(7.5, 7.5))
    gs = GridSpec(2, 2, width_ratios=[6, 1.3], height_ratios=[1.3, 6], wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)

    ax.scatter(xs, ys, s=sizes, color=BLUE, marker="s", linewidths=0)
    ax.axvline(gene_hub + 0.5, ls="--", color="red", lw=0.8)
    ax.axhline(met_hub + 0.5, ls="--", color="red", lw=0.8)
    ax.set_xlim(0.5, N_GENE + 0.5); ax.set_ylim(0.5, N_MET + 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(1.2)

    axt.bar(np.arange(1, len(gy) + 1), gy, width=1.0, color=BLUE, linewidth=0)
    axt.axvline(gene_hub + 0.5, ls="--", color="red", lw=0.8)
    axt.set_ylim(0, gy.max()); axt.set_xticks([]); axt.set_yticks([])
    axt.spines[["top", "right"]].set_visible(False)

    axr.barh(np.arange(1, len(mx) + 1), mx, height=1.0, color=BLUE, linewidth=0)
    axr.axhline(met_hub + 0.5, ls="--", color="red", lw=0.8)
    axr.set_xlim(0, mx.max()); axr.set_xticks([]); axr.set_yticks([])
    axr.spines[["top", "right"]].set_visible(False)

    tag = ct.replace(" ", "_").replace("+", "")
    if labeled:
        ax.set_xlabel("Genes (ranked by degree)", fontsize=11)
        ax.set_ylabel("Metabolites (ranked by degree)", fontsize=11)
        axt.set_ylabel("# metabolites", fontsize=9)
        axr.set_xlabel("# genes", fontsize=9)
        out = f"{OUTDIR}figure2B_{tag}_full_labeled.png"
    else:
        out = f"{OUTDIR}figure2B_{tag}_full.png"
    fig.savefig(out, dpi=600, bbox_inches="tight"); plt.close(fig)
    print("saved %s | genes %d (hub<=rank %d) metabolites %d (hub<=rank %d) pairs %d"
          % (out, len(genes), gene_hub, len(mets), met_hub, len(sub)))


if __name__ == "__main__":
    make_panel("Macrophage", labeled=True)
    make_panel("Macrophage", labeled=False)
    for ct in ["MEGA", "CD14 Mono", "Mature B"]:
        make_panel(ct, labeled=False)
