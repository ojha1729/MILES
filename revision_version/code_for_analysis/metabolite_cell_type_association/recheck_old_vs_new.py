"""Old-rule vs final-rule numbers for the Reviewer 5 Major 3 response."""
import numpy as np
import pandas as pd
import rf_accuracy_summary as rf
import univariate_classifier as uc
from rf_new_rule_analysis import old_value

CTS = uc.CELL_TYPES
TH = 0.565
ct, bulk, prop, conf, ids = rf.load()
D = f"{uc.FOLDER}named_metab_fitting/rf_rerun/"
mean = pd.read_csv(D + "summary_real_newreal.csv").set_index(["cell_type","metabolite_id"])["mean"].unstack().reindex(index=CTS, columns=ids).values  # final-rule means (re-run)
oldv = old_value(ct)
p = pd.read_csv(D + "predictable_pvalues.csv")
P = p[p.model.isin(CTS)].pivot(index="metabolite_id", columns="model", values="empirical_p").reindex(index=ids, columns=CTS).values.T
cp = p[p.model == "conf"].drop_duplicates("metabolite_id").set_index("metabolite_id")["empirical_p"].reindex(ids).values
cm = pd.read_csv(D + "summary_conf_newreal.csv").drop_duplicates("metabolite_id").set_index("metabolite_id")["mean"].reindex(ids).values

lo = oldv >= 0.65
d = (oldv - mean)[lo]
print("pairs with old value >= 0.65:", lo.sum(), "| mean shift old-new:", round(d.mean(), 3), "| median:", round(np.median(d), 3))
print("  still p<0.05:", (P[lo] < 0.05).sum(), "(%.1f%%)" % (100 * (P[lo] < 0.05).mean()))
print("  p<0.05 and confounder p>=0.05:", ((P < 0.05) & (cp[None, :] >= 0.05))[lo].sum())
print("  mean>=0.565 and p<0.05:", ((mean >= TH) & (P < 0.05))[lo].sum())

J = np.load("rf_s6_row_to_metab.npy")
good = J[J >= 0]
print("old S6 rows matched:", len(good), "of", len(J))
sig_any = (P < 0.05).any(0)
conf_ok = cp >= 0.05
print("old S6 metabolites significant in >=1 cell type:", sig_any[good].sum(), "| and confounder p>=0.05:", (sig_any & conf_ok)[good].sum())
cnt = ((mean >= TH) & (P < 0.05)).sum(0)
hm = (cm < TH) & ((cnt == 1) | (cnt >= 4))
print("new heatmap set:", hm.sum(), "| overlap with old S6 set:", hm[good].sum(),
      "| pct of new in old: %.1f" % (100 * hm[good].sum() / hm.sum()), "| pct of old in new: %.1f" % (100 * hm[good].sum() / len(good)))
