"""Do the same genes keep showing up in the sig set across the 100 iterations?

Uses the per-gene selection counts saved by sig_set_stability.py (sig_stability/selection_freq_<ct>.npz).
For each cell type x metabolite, "core" genes are those in the sig set in >= T of 100 iterations (T = 50, 80).
- core genes: number of such genes
- share of sig set from core: of all (iteration, gene) selections, the fraction made by core genes,
  i.e. on average what fraction of an iteration's sig set consists of core genes
- core recovery: mean selection frequency of core genes / 100, i.e. on average what fraction of the
  core is found in a given iteration
"""
import numpy as np
import pandas as pd

import univariate_classifier as uc

IN_DIR, THRESHOLDS, N_RUNS = "sig_stability", [50, 80], 100


def gini_normalized(f, n_runs=N_RUNS):
    """Concentration of a gene count vector: 0 = all genes selected equally often (uniform),
    1 = the same genes in every iteration. Gini divided by its maximum, 1 - kbar/d."""
    d, total = len(f), f.sum()
    if total == 0:
        return np.nan
    c = np.sort(f)
    gini = 2 * np.sum(np.arange(1, d + 1) * c) / (d * total) - (d + 1) / d
    return gini / (1 - total / (n_runs * d))

if __name__ == "__main__":
    flags = pd.read_csv(f"{IN_DIR}/sig_set_stability_per_metabolite.csv",
                        usecols=["cell type", "metabolite", "name", "reported (S6 acc>=0.65)"])
    rows, core_lists = [], []
    for ct in uc.CELL_TYPES:
        z = np.load(f"{IN_DIR}/selection_freq_{ct}.npz", allow_pickle=True)
        F, genes, mets = z["freq"].astype(int), z["genes"], z["metabolites"]
        total = F.sum(axis=1)
        for i, met in enumerate(mets):
            f = F[i]
            row = {"cell type": ct, "metabolite": met, "mean sig-set size": total[i] / 100,
                   "genes ever selected": int((f > 0).sum()),
                   "normalized Gini": gini_normalized(f)}
            for t in THRESHOLDS:
                core = f >= t
                row[f"core genes (>={t}%)"] = int(core.sum())
                row[f"share of sig set from core (>={t}%)"] = f[core].sum() / total[i] if total[i] else np.nan
                row[f"core recovery per iteration (>={t}%)"] = f[core].mean() / 100 if core.any() else np.nan
            rows.append(row)
            for g in np.flatnonzero(f >= THRESHOLDS[0]):
                core_lists.append((ct, met, genes[g], int(f[g])))

    res = pd.DataFrame(rows).merge(flags, on=["cell type", "metabolite"])
    res.to_csv(f"{IN_DIR}/sig_set_core_per_metabolite.csv", index=False)
    cores = pd.DataFrame(core_lists, columns=["cell type", "metabolite", "gene", "selected in (of 100)"])
    cores = cores.merge(flags, on=["cell type", "metabolite"])
    cores.sort_values(["cell type", "metabolite", "selected in (of 100)"], ascending=[True, True, False]) \
         .to_csv(f"{IN_DIR}/sig_set_core_genes.csv", index=False)

    phi = pd.read_csv(f"{IN_DIR}/sig_set_stability_per_metabolite.csv", usecols=["cell type", "metabolite", "Phi"])
    res = res.merge(phi, on=["cell type", "metabolite"])
    res.to_csv(f"{IN_DIR}/sig_set_core_per_metabolite.csv", index=False)
    metric_cols = ["normalized Gini", "Phi"] + [c for c in res.columns if c.startswith(("mean sig-set", "core", "share"))]
    by_ct = res.groupby("cell type")[metric_cols].median().loc[uc.CELL_TYPES]
    by_ct.to_csv(f"{IN_DIR}/sig_set_core_by_celltype.csv")

    pd.set_option("display.width", 250, "display.max_columns", 20)
    print("Median per cell type over 1000 metabolites\n", by_ct.round(3), "\n")
    for label, d in [("All pairs", res), ("Reported pairs (S6 acc>=0.65)", res[res["reported (S6 acc>=0.65)"]])]:
        print(f"{label} (n={len(d)}):")
        g, p = d["normalized Gini"], d["Phi"]
        print(f"  normalized Gini {g.median():.3f} [IQR {g.quantile(.25):.3f}-{g.quantile(.75):.3f}, "
              f"range {g.min():.3f}-{g.max():.3f}] | Phi {p.median():.3f} | Spearman(Gini, Phi) {g.corr(p, method='spearman'):.2f}")
        print(f"  mean sig-set size {d['mean sig-set size'].median():.0f}, genes ever selected {d['genes ever selected'].median():.0f}")
        for t in THRESHOLDS:
            c, s, r = d[f"core genes (>={t}%)"], d[f"share of sig set from core (>={t}%)"], d[f"core recovery per iteration (>={t}%)"]
            print(f"  core >={t}%: {c.median():.0f} genes [IQR {c.quantile(.25):.0f}-{c.quantile(.75):.0f}] | "
                  f"share of sig set {s.median():.2f} [IQR {s.quantile(.25):.2f}-{s.quantile(.75):.2f}] | "
                  f"recovered per iteration {r.median():.2f}")
