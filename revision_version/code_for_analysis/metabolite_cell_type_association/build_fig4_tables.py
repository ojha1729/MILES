"""Rebuild the Figure 4A heatmap input and the full predictable-metabolite table under the new rule.

New rule: mean balanced accuracy over 100 splits; "significant" = empirical p < 0.05 vs the per-model null;
"highly predictable" = mean >= 0.57. Confounder exclusion applied at the matching threshold.

Heatmap (Option 1, analog of the original Figure 4A): drop metabolites with confounder mean >= 0.57;
count = # cell types with mean >= 0.57; rows = (count==1) + (count>=4); columns = 17 cell-type means.

Full table: all metabolites significant (p<0.05) in >=1 cell type after removing confounder-significant ones,
with both counts, the per-cell-type means, confounder mean and p, and a category flag (heatmap member or not).
"""
import numpy as np
import pandas as pd

import univariate_classifier as uc
from check_named_hubs import names

D = f"{uc.FOLDER}named_metab_fitting/rf_rerun/"
CTS = uc.CELL_TYPES
TH = 0.565   # "0.57" after rounding to two decimals

ids = pd.read_csv(f"{uc.FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv", nrows=0).columns.tolist()
nm = names.drop_duplicates("metab").set_index("metab").reindex(ids)
name, formula = nm["name"].values, nm["formula"].values


def wide(df, val, col="cell_type"):
    return df.set_index(["metabolite_id", col])[val].unstack(col).reindex(index=ids, columns=CTS)


real = wide(pd.read_csv(f"{D}summary_real_newreal.csv"), "mean")
p = pd.read_csv(f"{D}predictable_pvalues.csv")
P = wide(p[p.model.isin(CTS)].rename(columns={"model": "cell_type"}), "empirical_p")
confm = pd.read_csv(f"{D}summary_conf_newreal.csv").drop_duplicates("metabolite_id").set_index("metabolite_id")["mean"].reindex(ids)
confp = p[p.model == "conf"].drop_duplicates("metabolite_id").set_index("metabolite_id")["empirical_p"].reindex(ids)

R = real.values
count_high = ((R >= TH) & (P.values < 0.05)).sum(1)
count_sig = (P.values < 0.05).sum(1)

# ---- heatmap input (highly-predictable rule, conf mean < 0.57) ----
keep_h = confm.values < TH          # highly predictable: confounder mean < 0.57
keep_s = confp.values >= 0.05       # significant set: confounder not significant
in_heatmap = keep_h & ((count_high == 1) | (count_high >= 4))
hm = pd.DataFrame(R, columns=CTS)
hm.insert(0, "name", name); hm.insert(0, "formula", formula)
hm["count"] = count_high
hm["confounders"] = confm.values
hm = hm[in_heatmap].reset_index(drop=True)
hm.to_excel(f"{D}accuracy_df_newrule.xlsx", index=False)

# ---- full table: significant in >=1 ct, confounder mean < 0.57 (same exclusion as the heatmap) ----
in_full = (keep_s & (count_sig >= 1)) | in_heatmap
full = pd.DataFrame(R, columns=CTS)
full.insert(0, "metabolite_name", name); full.insert(0, "metabolite_id", ids)
full["count_significant_p05"] = count_sig
full["count_highly_predictable_0.57"] = count_high
full["confounder_mean"] = confm.values
full["confounder_emp_p"] = confp.values
full["category"] = np.where(in_heatmap, "highly predictable (in heatmap)", "significant only")
full = full[in_full].reset_index(drop=True)
full.to_excel(f"{D}predictable_metabolites_full.xlsx", index=False)

print("heatmap rows (highly predictable, conf<0.57, count==1 or >=4): %d" % in_heatmap.sum())
print("  of which cell-type-specific (count==1): %d | pan-cell-type (count>=4): %d" % ((in_heatmap & (count_high == 1)).sum(), (in_heatmap & (count_high >= 4)).sum()))
print("full table rows (significant p<0.05 in >=1 ct, conf not significant): %d" % in_full.sum())
print("  category counts:\n", full["category"].value_counts().to_string())
print("files:", f"{D}accuracy_df_newrule.xlsx", "|", f"{D}predictable_metabolites_full.xlsx")
