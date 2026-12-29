"""Figure 2A, regenerated with a log y-axis (reviewer request).

Boxplot per cell type of the number of genes associated with each metabolite (nominal p < 0.005),
i.e. the metabolite degree distribution in each cell type. Cell types ordered by median (decreasing).
Data rebuilt from the local 75th-percentile results (reproduce Table S1A).
Fonts/sizes match the original R figure: Arial, x tick labels 20, y tick labels 12, black; no axis titles.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

import univariate_classifier as uc

# match the R figure: Arial. Arial is proprietary and not on this machine, so use Liberation Sans,
# which is metrically identical to Arial (same glyph widths/spacing).
import glob
_lib = glob.glob("/home/oabhi/Miscc/fontenv/**/LiberationSans-Regular.ttf", recursive=True)
_arial = [f.name for f in font_manager.fontManager.ttflist if "arial" in f.name.lower()]
if _arial:
    plt.rcParams["font.family"] = "Arial"; used = "Arial"
elif _lib:
    font_manager.fontManager.addfont(_lib[0])
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_lib[0]).get_name()
    used = "Liberation Sans (Arial-metric)"
else:
    plt.rcParams["font.family"] = "DejaVu Sans"; used = "DejaVu Sans fallback"
print("font:", used)

OUT = "/home/oabhi/Miscc/BMC Biology Review/figure_related_revisions/figure2A_numgenespermet_log.png"

# metabolite degree (number of associated genes) per cell type
data = {}
for ct in uc.CELL_TYPES:
    d = pd.read_csv(uc.out_path(ct, 0.75), usecols=["gene", "metabolite", "pval"])
    s = d[d["pval"] < 0.005]
    data[ct] = s.groupby("metabolite")["gene"].nunique().values

order = sorted(uc.CELL_TYPES, key=lambda c: np.median(data[c]), reverse=True)
vals = [data[c] for c in order]

fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=True,
                flierprops=dict(marker="o", markersize=2, markerfacecolor="gray", markeredgecolor="none", alpha=0.4))
for box in bp["boxes"]:
    box.set(facecolor="lightblue", edgecolor="black", linewidth=1)
for el in ["whiskers", "caps", "medians"]:
    for item in bp[el]:
        item.set(color="black", linewidth=1)

ax.set_yscale("log")
ax.set_yticks([1, 5, 10, 25, 50, 100, 200, 400])
ax.set_yticklabels([1, 5, 10, 25, 50, 100, 200, 400])
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels(order, rotation=45, ha="right", fontsize=20, color="black")
ax.tick_params(axis="y", labelsize=12, colors="black")
ax.set_xlabel(""); ax.set_ylabel("")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)

fig.tight_layout()
fig.savefig(OUT, dpi=600, bbox_inches="tight")
print("saved", OUT)
print("cell types by median metabolite degree:", [(c, int(np.median(data[c]))) for c in order])
