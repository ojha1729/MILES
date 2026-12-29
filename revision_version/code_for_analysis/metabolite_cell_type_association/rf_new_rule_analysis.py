"""Random Forest accuracies under the new reporting rule (mean over all 100 splits; median also reported),
cutoff recounts, and calibration against the shuffled-abundance null.

Outputs: rf_model_summary.csv (17,000 models), rf_null_calibration.csv, printed summary.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import kl_proptest as kp
import rf_accuracy_summary as rf
import univariate_classifier as uc
from check_named_hubs import names

CTS = uc.CELL_TYPES
SW = os.path.join(uc.FOLDER, "named_metab_fitting/classification_results_random/saturated")
OLD_SWITCH = 0.5097  # verified on Table S6: mean <= 0.5096 reported as mean, mean >= 0.5098 reported as the 11th highest accuracy


def old_value(a):
    """Value reported in Table S6 (verified against S6, 1,564 of 1,564 entries): mean if mean <= 0.5097, else 11th highest of 100."""
    m = a.mean(-1)
    return np.where(m > OLD_SWITCH, np.sort(a, -1)[..., -11], m)


def load_null(ids):
    """Shuffled-abundance null: (n_shuffles, 17, 1000) medians over 10 splits, aligned to metabolite IDs."""
    idx = {m: i for i, m in enumerate(ids)}
    out, res = [], sorted(glob.glob(f"{SW}/res*"), key=lambda p: int(p.split("res")[-1]))
    for r in res:
        arr = np.full((len(CTS), 1000), np.nan)
        files = glob.glob(f"{r}/test_scores_sig_genes_ct_*_metab_index_*.csv")
        if len(files) != 17 * 28:
            continue  # incomplete shuffle (res10)
        for k, c in enumerate(CTS):
            for f in glob.glob(f"{r}/test_scores_sig_genes_ct_{c}_metab_index_*.csv"):
                d = pd.read_csv(f)
                arr[k, [idx[m] for m in d["metab"]]] = d["Test accuracy"].values
        out.append(arr)
    return np.stack(out)


if __name__ == "__main__":
    ct, bulk, prop, conf, ids = rf.load()                       # ct: (17, 1000, 100)
    nm = names.drop_duplicates("metab").set_index("metab").reindex(ids)["name"].values
    srt = np.sort(ct, -1)

    # ---------- 1. model summary ----------
    mean, med, sd = ct.mean(-1), np.median(ct, -1), ct.std(-1, ddof=1)
    p025, p975 = np.quantile(ct, 0.025, axis=-1), np.quantile(ct, 0.975, axis=-1)
    oldv = old_value(ct)
    rows = pd.DataFrame({
        "cell type": np.repeat(CTS, 1000), "metabolite ID": np.tile(ids, 17), "metabolite name": np.tile(nm, 17),
        "mean": mean.ravel(), "median": med.ravel(), "SD across splits": sd.ravel(),
        "2.5th percentile": p025.ravel(), "97.5th percentile": p975.ravel(), "previous rule value (S6)": oldv.ravel()})
    rows.to_csv("rf_model_summary.csv", index=False)

    # validate against S6
    s6 = pd.read_excel("Additional file 2.xlsx", sheet_name="Table S6")
    S = s6[CTS].values.astype(float)
    J = np.load("rf_s6_row_to_metab.npy"); good = np.flatnonzero(J >= 0)
    err = max(np.abs(oldv[:, J[i]] - S[i]).max() for i in good)
    print(f"[check] previous-rule values vs Table S6 on {len(good)} matched rows: max abs diff {err:.2e}")

    # ---------- 2. how much lower are the new values ----------
    lo, hi = oldv >= 0.65, None
    print("\n[shift] models reported >= 0.65 under the previous rule: %d (S6 has %d entries)" % (lo.sum(), (S >= 0.65).sum()))
    print("        for those models: previous-rule value median %.3f | mean over splits median %.3f (IQR %.3f-%.3f) | median over splits %.3f | mean shift %.3f" % (
        np.median(oldv[lo]), np.median(mean[lo]), np.quantile(mean[lo], .25), np.quantile(mean[lo], .75), np.median(med[lo]), np.median(oldv[lo] - mean[lo])))
    print("        all 17,000 models: median of mean %.3f, SD of mean %.3f, max mean %.3f, models with mean >= 0.60: %d, >= 0.65: %d" % (
        np.median(mean), mean.std(), mean.max(), (mean >= 0.60).sum(), (mean >= 0.65).sum()))

    # ---------- 3. recount cutoffs ----------
    def counts(a, c=0.65):
        n_ct = (a >= c).sum(0)                          # per metabolite, number of cell types
        return {"models": int((a >= c).sum()), "metabolites >=1 ct": int((n_ct >= 1).sum()),
                "1-3 ct": int(((n_ct >= 1) & (n_ct <= 3)).sum()), ">=4 ct": int((n_ct >= 4).sum())}
    print("\n[cutoff 0.65] previous rule:", counts(oldv)); print("              mean         :", counts(mean)); print("              median       :", counts(med))
    print("[cutoff 0.60] previous rule:", counts(oldv, .6)); print("              mean         :", counts(mean, .6)); print("              median       :", counts(med, .6))

    # named examples
    print("\n[examples] previous rule -> mean (median)")
    for label, pat, k in [("L-Glutathione (reduced)", r"^L-Glutathione \(reduced\)$", "Plasma B"), ("TG(49:1)", r"^TG\(49:1\)", "NK"),
                          ("Metformin", r"^Metformin$", None), ("PE(O-38:5)", r"^PE\(O-38:5\)", None)]:
        js = [j for j in range(1000) if isinstance(nm[j], str) and pd.Series([nm[j]]).str.contains(pat, regex=True).iloc[0]]
        for j in js:
            if k:
                ki = CTS.index(k); print(f"  {label} [{ids[j]}] {k}: {oldv[ki, j]:.3f} -> {mean[ki, j]:.3f} ({med[ki, j]:.3f})")
            else:
                print(f"  {label} [{ids[j]}]: cell types >=0.65: previous {int((oldv[:, j] >= .65).sum())}, mean {int((mean[:, j] >= .65).sum())}, median {int((med[:, j] >= .65).sum())}")

    # proportions vs transcriptome (paper: <9% of metabolites better predicted by proportions than by any single cell type)
    def prop_better(a_ct, a_prop):
        return int((a_prop > a_ct.max(0)).sum())
    print("\n[proportions vs transcriptome] metabolites predicted better by cell-type proportions than by any single cell type (of 1000):")
    print("   previous rule:", prop_better(oldv, old_value(prop)), "| mean:", prop_better(mean, prop.mean(-1)), "| median:", prop_better(med, np.median(prop, -1)))

    # ---------- 4. overlap with KL-4 differentially abundant metabolites (CD14 Mono) ----------
    kl = kp.kl_pvalues(0.75); kl4 = (kl["KL4"] < 0.05).values
    k14 = CTS.index("CD14 Mono")
    conf_old, conf_mean, conf_med = old_value(conf), conf.mean(-1), np.median(conf, -1)
    print("\n[KL-4 overlap, CD14 Mono] KL-4 significant metabolites:", int(kl4.sum()))
    for label, a, cf in [("previous rule", oldv[k14], conf_old), ("mean", mean[k14], conf_mean), ("median", med[k14], conf_med)]:
        for c in (0.6, 0.65):
            sel = (a > c) & (cf < 0.6)
            ov = int((sel & kl4).sum()); p = hypergeom.sf(ov - 1, 1000, int(kl4.sum()), int(sel.sum())) if sel.sum() else np.nan
            print(f"   {label:13s} cutoff >{c}: prioritized {int(sel.sum()):4d} | overlap with KL-4 set {ov:3d} | hypergeometric p = {p:.3g}")

    # ---------- 5. shuffled-abundance null ----------
    null = load_null(ids)                              # (n_shuffles, 17, 1000), medians of 10 splits
    print(f"\n[null] complete shuffles: {null.shape[0]} (each 17 cell types x 1000 metabolites, median of 10 splits) -> {null.size:,} values")
    nv = null.ravel(); nv = nv[~np.isnan(nv)]
    print("   null accuracy: mean %.3f, SD %.3f | quantiles 90/95/99/99.9%%: %s" % (nv.mean(), nv.std(), np.round(np.quantile(nv, [.9, .95, .99, .999]), 3)))
    print("   fraction of null models >= 0.60: %.4f | >= 0.65: %.5f | >= 0.70: %.6f" % ((nv >= .6).mean(), (nv >= .65).mean(), (nv >= .7).mean()))
    # like-for-like real statistic: median of 10 randomly chosen splits (same statistic as the null)
    rng = np.random.default_rng(0)
    pick = np.argsort(rng.random(ct.shape), axis=-1)[..., :10]
    real10 = np.median(np.take_along_axis(ct, pick, -1), -1)
    print("\n   real vs null (null = median of 10 splits, so real is also summarized as a median of 10 random splits):")
    rows2 = []
    for c in (0.55, 0.6, 0.65, 0.7):
        fr, fn = (real10 >= c).mean(), (nv >= c).mean()
        rows2.append({"cutoff": c, "real models >= cutoff": int((real10 >= c).sum()), "fraction real": fr, "fraction null": fn,
                      "empirical FDR (null/real)": fn / fr if fr else np.nan, "real mean-of-100 >= cutoff": int((mean >= c).sum())})
    cal = pd.DataFrame(rows2); cal.to_csv("rf_null_calibration.csv", index=False); print(cal.round(5).to_string(index=False))
    q99 = np.quantile(nv, .99); q999 = np.quantile(nv, .999)
    print("   real models above the null 99th percentile (%.3f): %d of 17,000 (%.1f%%; %.0f expected by chance)" % (q99, (real10 > q99).sum(), 100 * (real10 > q99).mean(), 170))
    print("   real models above the null 99.9th percentile (%.3f): %d (%.0f expected)" % (q999, (real10 > q999).sum(), 17))
    # per cell type: real vs null
    pc = pd.DataFrame({"cell type": CTS, "null mean": null.mean(axis=(0, 2)), "null 99th": np.quantile(null, .99, axis=(0, 2)),
                       "real mean of means": mean.mean(1), "real >null 99th": [(real10[k] > np.quantile(null[:, k], .99)).sum() for k in range(17)]})
    print("\n", pc.round(3).to_string(index=False))
