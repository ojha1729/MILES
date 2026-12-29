"""Compare the null (rf_rerun/null_accuracies.npz) with the existing real accuracies (rf_accuracies_cache.npz).
Writes new files only into rf_rerun/. No multiple-testing adjustment."""
import os
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rf_accuracy_summary as ras
import univariate_classifier as uc

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MILES_data/named_metab_fitting/rf_rerun/")
z = np.load(OUT + "null_accuracies.npz", allow_pickle=True)
null, cts = z["acc"], [str(c) for c in z["cell_types"]]
ct, _, _, _, ids = ras.load()
assert [str(c) for c in uc.CELL_TYPES] == cts, "cell type order mismatch"
assert null.shape == (17, 100, 100) and ct.shape == (17, 1000, 100)
print("NaN counts: null", int(np.isnan(null).sum()), "real", int(np.isnan(ct).sum()))
nm = np.nanmean(null, axis=2)   # (17,100)
rm = np.nanmean(ct, axis=2)     # (17,1000)
nan_null = np.isnan(null).sum(axis=(1, 2)); nan_real = np.isnan(ct).sum(axis=(1, 2))
assert not np.isnan(nm).any() and not np.isnan(rm).any(), "NaN means present"

rows = []
for c, name in enumerate(cts):
    v = nm[c]
    rows.append(dict(cell_type=name, null_mean=v.mean(), null_sd=v.std(ddof=1), null_min=v.min(), null_max=v.max(),
                     null_p95=np.percentile(v, 95), shapiro_p=st.shapiro(v).pvalue,
                     nan_null_entries=int(nan_null[c]), nan_real_entries=int(nan_real[c])))
summ = pd.DataFrame(rows)
p = (1 + (nm[:, None, :] >= rm[:, :, None]).sum(axis=2)) / 101.0   # (17,1000)
above = (rm > nm.max(axis=1)[:, None])
cnt = pd.DataFrame(dict(cell_type=cts, n_metabolites=rm.shape[1], n_above_all_100_nulls=above.sum(1),
                        n_emp_p_lt_0_05=(p < 0.05).sum(1)))
pd.DataFrame(nm.T, columns=cts).rename_axis("labeling").to_csv(OUT + "null_means_per_labeling.csv")
summ.to_csv(OUT + "null_summary_per_celltype.csv", index=False)
cnt.to_csv(OUT + "real_vs_null_counts_per_celltype.csv", index=False)
long = pd.DataFrame(dict(cell_type=np.repeat(cts, 1000), metabolite=np.tile(ids.astype(str), 17),
                         real_mean=rm.ravel(), empirical_p=p.ravel()))
long.to_csv(OUT + "empirical_p_per_metabolite_celltype.csv", index=False)
fig, axs = plt.subplots(3, 6, figsize=(20, 10))
for c, ax in enumerate(axs.ravel()[:17]):
    st.probplot(nm[c], dist="norm", plot=ax)
    ax.set_title(f"{cts[c]} (SW p={summ.shapiro_p[c]:.2g})", fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
axs.ravel()[17].axis("off")
fig.suptitle("Q-Q plots of 100 null means per cell type"); fig.tight_layout()
fig.savefig(OUT + "null_qq_plots.png", dpi=120)
files = ["null_means_per_labeling.csv", "null_summary_per_celltype.csv", "real_vs_null_counts_per_celltype.csv",
         "empirical_p_per_metabolite_celltype.csv", "null_qq_plots.png"]
assert all(os.path.getsize(OUT + f) > 0 for f in files)
pd.set_option("display.width", 250)
print(summ.merge(cnt, on="cell_type").round(4).to_string())
print("written:", *[OUT + f for f in files], sep="\n")
