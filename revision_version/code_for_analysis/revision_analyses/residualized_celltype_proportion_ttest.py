"""Sensitivity analysis: per-cell-type residualization of metabolites on THAT cell type's proportion,
then the binarized Welch t-test for that cell type's genes.

For each cell type ct:
1. Every metabolite (named_metab_saturated_1000.csv) is regressed by OLS on intercept + proportion of ct
   across the 119 patients (vectorized lstsq). Residuals replace the metabolite values.
2. The existing association method (univariate_classifier: strict > 75th percentile split, Welch t-test,
   zeros -> NaN, BH FDR) is run unchanged for ct's genes on these residuals.
   Output: metab_binary_univariate_res_<ct>_resprop_ct.csv
3. Sanity checks: max |corr(residual, prop_ct)|, per-metabolite R^2 (resprop_ct_metabolite_r2.csv),
   # significant pairs (p < 0.005) baseline vs residualized.
4. Hub comparison vs the 0.75 baseline (resprop_ct_hub_comparison.csv).
5. Named-example ranks (resprop_ct_named_examples.csv).
6. Control: same as 1-5 with prop_ct permuted across patients (seeds 0-4), in memory only
   (resprop_ct_permutation_control.csv).

Usage: python residualized_celltype_proportion_ttest.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import univariate_classifier as uc
from compare_quantiles_topk import P_THRESH, top
from residualized_proportion_ttest import METAB_FILE, N_GENES, N_METS, PROP_FILE, QUANTILE, degrees, rank_of, run_resid

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(5)
EXAMPLES = [("gene", "TDO2", "Mature B"), ("gene", "SERPINE1", "MEGA"), ("gene", "GNG11", "cDC"),
            ("metabolite", "r.neg.31", "CD8 T cells"), ("metabolite", "r.neg.31", "Naive CD4+ T")]


def res_ct_path(ct):
    return uc.out_path(ct, QUANTILE).replace(".csv", "_resprop_ct.csv")


def residualize_ct(metab, p):
    """OLS of every metabolite on intercept + single proportion vector p. Returns residuals, R^2, max |corr|."""
    M = metab.values.astype(float)
    D = np.column_stack([np.ones(len(p)), p])
    beta, *_ = np.linalg.lstsq(D, M, rcond=None)
    R = M - D @ beta
    r2 = 1 - (R ** 2).sum(0) / ((M - M.mean(0)) ** 2).sum(0)
    pc, Rc = p - p.mean(), R - R.mean(0)
    corr = (pc @ Rc) / (np.linalg.norm(pc) * np.linalg.norm(Rc, axis=0))
    return pd.DataFrame(R, columns=metab.columns), r2, float(np.nanmax(np.abs(corr)))


def degrees_df(d):
    """Same as degrees(path) but from an in-memory result table."""
    all_g, all_m = d["gene"].unique(), d["metabolite"].unique()
    s = d[d["pval"] < P_THRESH]
    g = s.groupby("gene")["metabolite"].nunique().reindex(all_g, fill_value=0)
    m = s.groupby("metabolite")["gene"].nunique().reindex(all_m, fill_value=0)
    return g, m, len(s), len(d)


def compare_row(bg, bm, rg, rm):
    rg, rm = rg.reindex(bg.index, fill_value=0), rm.reindex(bm.index, fill_value=0)
    return {"hub_gene_overlap_pct": round(100 * len(top(bg, N_GENES) & top(rg, N_GENES)) / N_GENES, 1),
            "hub_metab_overlap_pct": round(100 * len(top(bm, N_METS) & top(rm, N_METS)) / N_METS, 1),
            "spearman_gene_degree": round(spearmanr(bg, rg).statistic, 3),
            "spearman_metab_degree": round(spearmanr(bm, rm).statistic, 3)}, rg, rm


def example_ranks(ct, rg, rm):
    out = {}
    for kind, name, ect in EXAMPLES:
        if ect == ct:
            out[f"{name}_rank"], out[f"{name}_degree"] = rank_of(rg if kind == "gene" else rm, name)
    return out


def main():
    metab = pd.read_csv(METAB_FILE)
    prop = pd.read_csv(PROP_FILE)[uc.CELL_TYPES]  # positional patient alignment, as in the rest of the pipeline
    pd.set_option("display.width", 250, "display.max_columns", 30)

    rows, r2_long, ex_rows, perm_rows = [], [], [], []
    for ct in uc.CELL_TYPES:
        p = prop[ct].values.astype(float)
        bg, bm, bn, _ = degrees(uc.out_path(ct, QUANTILE))

        # --- real residualization ---
        resid, r2, maxcorr = residualize_ct(metab, p)
        res = run_resid(ct, resid)
        res.to_csv(res_ct_path(ct))
        rg, rm, rn, ntot = degrees_df(res)
        cmp, rg, rm = compare_row(bg, bm, rg, rm)
        r2_long.append(pd.DataFrame({"cell_type": ct, "metabolite": metab.columns, "r2": r2}))
        rows.append({"cell_type": ct, "n_pairs": ntot, "max_abs_corr_resid_prop": maxcorr,
                     "r2_median": round(float(np.median(r2)), 4), "r2_min": round(float(r2.min()), 4),
                     "r2_max": round(float(r2.max()), 4),
                     "sig_pairs_baseline": bn, "sig_pairs_resprop_ct": rn, **cmp})
        for kind, name, ect in EXAMPLES:
            if ect == ct:
                b, r = (bg, rg) if kind == "gene" else (bm, rm)
                (br, bd), (rr, rd) = rank_of(b, name), rank_of(r, name)
                ex_rows.append({"kind": kind, "name": name, "cell_type": ct, "baseline_rank": br,
                                "baseline_degree": bd, "resprop_ct_rank": rr, "resprop_ct_degree": rd})

        # --- permutation control: prop_ct shuffled across patients ---
        for seed in SEEDS:
            pp = np.random.default_rng(seed).permutation(p)
            presid, pr2, pmax = residualize_ct(metab, pp)
            pg, pm, pn, _ = degrees_df(run_resid(ct, presid))
            pcmp, pg, pm = compare_row(bg, bm, pg, pm)
            perm_rows.append({"cell_type": ct, "seed": seed, "max_abs_corr_resid_prop": pmax,
                              "r2_median": round(float(np.median(pr2)), 4), "r2_max": round(float(pr2.max()), 4),
                              "sig_pairs_baseline": bn, "sig_pairs_perm": pn, **pcmp,
                              **example_ranks(ct, pg, pm)})
        print("done", ct, rows[-1], flush=True)

    tbl = pd.DataFrame(rows).set_index("cell_type")
    tbl = pd.concat([tbl, tbl.agg(["median", "min", "max"])])
    tbl.to_csv(os.path.join(HERE, "resprop_ct_hub_comparison.csv"))
    pd.concat(r2_long).to_csv(os.path.join(HERE, "resprop_ct_metabolite_r2.csv"), index=False)
    ex = pd.DataFrame(ex_rows)
    ex.to_csv(os.path.join(HERE, "resprop_ct_named_examples.csv"), index=False)

    perm = pd.DataFrame(perm_rows)
    mcols = ["hub_gene_overlap_pct", "hub_metab_overlap_pct", "spearman_gene_degree", "spearman_metab_degree",
             "sig_pairs_perm", "r2_median"]
    mean = perm.groupby("cell_type", sort=False)[mcols].mean().round(3).reset_index().assign(seed="mean")
    summ = mean[mcols].agg(["median", "min", "max"]).reset_index(names="seed").assign(cell_type="ALL (of means)")
    perm = pd.concat([perm, mean, summ], ignore_index=True)
    perm.to_csv(os.path.join(HERE, "resprop_ct_permutation_control.csv"), index=False)

    print(tbl, "\n")
    print(ex, "\n")
    print(perm.to_string(), "\n")


if __name__ == "__main__":
    main()
