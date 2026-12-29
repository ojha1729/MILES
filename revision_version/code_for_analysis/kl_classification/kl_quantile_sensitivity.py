"""Sensitivity of the metabolite-KL associations to the percentile used to define high abundance.

Test: one-sided prop.test (validated against Table S8 at the 75th percentile), KL2 vs rest and KL4 vs rest,
1000 metabolites. Compared with the 75th-percentile result at nominal p < 0.05:
- number significant, overlap with the 75th-percentile set, retained % and the overlap expected by chance
- Spearman correlation of the p-values across all 1000 metabolites (cutoff-free)
- Fisher exact test (one-sided) as a small-sample check
- p-values of the metabolites highlighted in the paper
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

import kl_proptest as kp
from check_named_hubs import names

BASE, QUANTILES, ALPHA = 0.75, [0.60, 0.80, 0.90], 0.05


def fisher_p(q, metab, kl):
    M = metab.values
    high = M > np.quantile(M, q, axis=0)
    out = {}
    for k in (2, 4):
        g = kl == k
        out[f"KL{k}"] = [fisher_exact([[high[g, j].sum(), g.sum() - high[g, j].sum()],
                                       [high[~g, j].sum(), (~g).sum() - high[~g, j].sum()]], alternative="greater")[1]
                         for j in range(M.shape[1])]
    return pd.DataFrame(out, index=metab.columns)


if __name__ == "__main__":
    metab = pd.read_csv(kp.METAB_FILE)
    kl = pd.read_csv(kp.KL_FILE)["KL score"].values
    base = kp.kl_pvalues(BASE, metab=metab, kl=kl)
    fbase = fisher_p(BASE, metab, kl)
    n_all = len(base)

    rows = []
    for q in [BASE] + QUANTILES:
        res = base if q == BASE else kp.kl_pvalues(q, metab=metab, kl=kl)
        fres = fbase if q == BASE else fisher_p(q, metab, kl)
        for k in ("KL2", "KL4"):
            a, b = base[k] < ALPHA, res[k] < ALPHA
            fa, fb = fbase[k] < ALPHA, fres[k] < ALPHA
            rows.append({"percentile": int(q * 100), "KL group": k, "patients in high group": int(res["n high"].iloc[0]),
                         "significant (p<0.05)": int(b.sum()), "overlap with 75th": int((a & b).sum()),
                         "retained % of 75th set": round(100 * (a & b).sum() / a.sum(), 1),
                         "expected overlap by chance": round(a.sum() * b.sum() / n_all, 1),
                         "Spearman rho of p-values vs 75th": round(spearmanr(base[k], res[k]).statistic, 3),
                         "significant, Fisher exact": int(fb.sum()),
                         "overlap with 75th (Fisher)": int((fa & fb).sum())})
    tbl = pd.DataFrame(rows)
    tbl.to_csv("kl_quantile_sensitivity.csv", index=False)

    ids = names[names["name"].str.contains(r"^SM\(d42:2\)$|Cer\(d40:0\)", regex=True, na=False)
                & names["metab"].isin(base.index)].set_index("metab")
    hl = pd.DataFrame({"name": ids["name"]})
    for q in [BASE] + QUANTILES:
        res = base if q == BASE else kp.kl_pvalues(q, metab=metab, kl=kl)
        hl[f"KL4 p, {int(q * 100)}th"] = res.loc[ids.index, "KL4"].round(4)
    hl.to_csv("kl_quantile_highlighted.csv")

    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(tbl.to_string(index=False)); print(); print(hl.to_string())
