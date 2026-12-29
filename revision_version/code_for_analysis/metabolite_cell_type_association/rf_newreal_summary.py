"""Summaries of the re-run real models, old-vs-new consistency, and real-vs-null comparison with the NEW real means.
Reads rf_rerun/{real,bulk,prop,conf,null}_accuracies.npz; writes only new files (suffix _newreal) into rf_rerun/."""
import os
import numpy as np
import pandas as pd
import rf_accuracy_summary as ras

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MILES_data/named_metab_fitting/rf_rerun/")
pd.set_option("display.width", 250)
z = {k: np.load(OUT + f"{k}_accuracies.npz", allow_pickle=True) for k in ["real", "bulk", "prop", "conf", "null"]}
cts = [str(c) for c in z["real"]["cell_types"]]
ids = z["real"]["metabolite_ids"].astype(str)
real, null = z["real"]["acc"], z["null"]["acc"]
assert real.shape == (17, 1000, 100) and null.shape == (17, 100, 100)
for k in ["bulk", "prop", "conf"]:
    assert z[k]["acc"].shape == (1000, 100)
    print(k, "NaN:", int(np.isnan(z[k]["acc"]).sum()))
print("real NaN:", int(np.isnan(real).sum()), "null NaN:", int(np.isnan(null).sum()))

def stats(a):
    return dict(mean=np.nanmean(a, -1), median=np.nanmedian(a, -1), sd=np.nanstd(a, -1, ddof=1),
                p2_5=np.nanpercentile(a, 2.5, -1), p97_5=np.nanpercentile(a, 97.5, -1))

# 3. summary CSVs
s = stats(real)
pd.DataFrame(dict(cell_type=np.repeat(cts, 1000), metabolite_id=np.tile(ids, 17),
                  **{k: v.ravel() for k, v in s.items()})).to_csv(OUT + "summary_real_newreal.csv", index=False)
for k in ["bulk", "prop", "conf"]:
    s_k = stats(z[k]["acc"])
    pd.DataFrame(dict(model=k, metabolite_id=ids, **s_k)).to_csv(OUT + f"summary_{k}_newreal.csv", index=False)

# 4. old vs new
old, obulk, oprop, oconf, oids = ras.load()
assert (oids.astype(str) == ids).all()
rm, om = np.nanmean(real, 2), np.nanmean(old, 2)
rows = []
for c, name in enumerate(cts):
    d = rm[c] - om[c]
    rows.append(dict(cell_type=name, corr_new_old=np.corrcoef(rm[c], om[c])[0, 1], median_diff=np.median(d), mean_diff=d.mean(),
                     old_median_of_means=np.median(om[c]), new_median_of_means=np.median(rm[c])))
cons = pd.DataFrame(rows)
for k, o in [("bulk", obulk), ("prop", oprop), ("conf", oconf)]:
    n, ob = np.nanmean(z[k]["acc"], 1), np.nanmean(o, 1)
    cons.loc[len(cons)] = dict(cell_type=k, corr_new_old=np.corrcoef(n, ob)[0, 1], median_diff=np.median(n - ob),
                               mean_diff=(n - ob).mean(), old_median_of_means=np.median(ob), new_median_of_means=np.median(n))
cons.to_csv(OUT + "old_vs_new_consistency_newreal.csv", index=False)
print(cons.round(4).to_string())
print("overall real median of means: old %.4f new %.4f; mean diff (all units) %.5f" % (np.median(om), np.median(rm), (rm - om).mean()))

# 5. real vs null
nm = np.nanmean(null, 2)
p = (1 + (nm[:, None, :] >= rm[:, :, None]).sum(2)) / 101.0
pd.DataFrame(dict(cell_type=np.repeat(cts, 1000), metabolite=np.tile(ids, 17), real_mean=rm.ravel(),
                  empirical_p=p.ravel())).to_csv(OUT + "empirical_p_per_metabolite_celltype_newreal.csv", index=False)
old_cnt = pd.read_csv(OUT + "real_vs_null_counts_per_celltype.csv").set_index("cell_type")
def pi0(pv, lam=0.5):
    return min(1.0, np.mean(pv > lam) / (1 - lam))
rows = []
for c, name in enumerate(cts):
    rows.append(dict(cell_type=name, null_mean=nm[c].mean(), real_median_of_means=np.median(rm[c]),
                     real_minus_null=np.median(rm[c]) - nm[c].mean(),
                     old_n_above_all_100=old_cnt.loc[name, "n_above_all_100_nulls"],
                     new_n_above_all_100=int((rm[c] > nm[c].max()).sum()),
                     old_n_p_lt_0_05=old_cnt.loc[name, "n_emp_p_lt_0_05"], new_n_p_lt_0_05=int((p[c] < 0.05).sum()),
                     storey_pi0_new=pi0(p[c])))
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(OUT + "real_vs_null_counts_per_celltype_newreal.csv", index=False)
print(cmp_.round(4).to_string())
print("totals: above-all old %d new %d; p<0.05 old %d new %d" % (cmp_.old_n_above_all_100.sum(), cmp_.new_n_above_all_100.sum(),
                                                                 cmp_.old_n_p_lt_0_05.sum(), cmp_.new_n_p_lt_0_05.sum()))
