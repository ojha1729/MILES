"""Map each row of the old Table S6 (Additional file 2.xlsx) to a metabolite ID of the 1000-metabolite matrix.

S6 rows are identified only by formula and name, and names are not unique (e.g. adducts). For each row we take the
candidate IDs with the same formula and name, and keep the candidate whose old-rule accuracies (reconstructed from the
100-run pickles) reproduce the 17 cell-type values of that S6 row. Rows without a unique match get -1.

Output: rf_s6_row_to_metab.npy (index into the metabolite columns of named_metab_saturated_1000.csv, -1 if unmatched),
read by rf_new_rule_analysis.py and recheck_old_vs_new.py.
Usage: python make_s6_row_map.py [output.npy]
"""
import sys
import numpy as np
import pandas as pd
import rf_accuracy_summary as rf
import univariate_classifier as uc
from check_named_hubs import names
from rf_new_rule_analysis import old_value

TOL = 1e-6
out = sys.argv[1] if len(sys.argv) > 1 else "rf_s6_row_to_metab.npy"
CTS = uc.CELL_TYPES
ct, _, _, _, ids = rf.load()                        # ct: (17, 1000, 100) accuracies of the 100-run pickles
oldv = old_value(ct)                                # (17, 1000) value that the previous rule would report
s6 = pd.read_excel("Additional file 2.xlsx", sheet_name="Table S6")
S = s6[CTS].values.astype(float)
nm = names.drop_duplicates("metab").set_index("metab").reindex(ids)
J = np.full(len(s6), -1, dtype=int)
for i, r in s6.iterrows():
    cand = np.flatnonzero((nm["name"].values == r["name"]) & (nm["formula"].values == r["formula"]))
    ok = [j for j in cand if np.abs(oldv[:, j] - S[i]).max() < TOL]
    if len(ok) == 1:
        J[i] = ok[0]
    elif len(ok) > 1:
        print(f"row {i}: {len(ok)} candidates reproduce the values; keeping the first ({r['name']})")
        J[i] = ok[0]
np.save(out, J)
print(f"matched {(J >= 0).sum()} of {len(J)} S6 rows -> {out}")
