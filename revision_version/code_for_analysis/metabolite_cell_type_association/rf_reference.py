"""Straightforward sklearn/pandas reference for the Random Forest metabolite-prediction models.
Used only to verify rf_pipeline.py (bit-identical accuracies) and to profile one split.
Models: 'ct' (cell type transcriptome, sig gene set), 'bulk' (bulk transcriptome, sig gene set),
'prop' (cell type proportions), 'conf' (sex/type/site one-hot confounders).
"""
import os
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MILES_data") + "/"
BC = FOLDER + "batch_corrected/"
PARAM_GRID = {"n_estimators": [5, 10, 20, 50], "max_depth": [2, 4, 6, 8]}


def load_metab():
    return pd.read_csv(BC + "saturate_metabolites/named_metab_saturated_1000.csv")


def load_X(model, ct=None):
    if model == "ct":
        return pd.read_csv(f"{BC}saturate_genes/scaled_data_{ct}.csv")
    if model == "bulk":
        return pd.read_csv(BC + "saturate_genes/bulk_scaled.csv")
    if model == "prop":
        return pd.read_csv(BC + "rna_seq_processed/bmac_proportion_df.csv")
    if model == "conf":
        d = pd.read_csv(BC + "transformed_data/named_df_confounders_1000.csv").drop(['Sample ID', 'bmi', 'cluster'], axis=1)
        d['site'] = d['site'].astype('object')
        enc = OneHotEncoder(sparse_output=False)
        arr = enc.fit_transform(d[['sex', 'type', 'site']])
        return pd.DataFrame(arr, columns=enc.get_feature_names_out(['sex', 'type', 'site']))
    raise ValueError(model)


def label_from_metab(v):
    return (v > np.quantile(v, 0.75)).astype(int)


def label_from_seed(seed, n=119, k=30):
    y = np.zeros(n, dtype=int)
    y[np.random.default_rng(seed).choice(n, k, replace=False)] = 1
    return y


def ttest_pvals(Xtr, ytr):
    yb = np.asarray(ytr).astype(bool)
    _, p = stats.ttest_ind(Xtr[yb], Xtr[~yb], axis=0, equal_var=False)
    return p


def one_split(model, X, y, nrun):
    """Balanced accuracy on the test set for one split (NaN if no gene is selected)."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=nrun)
    if model in ("ct", "bulk"):
        p = ttest_pvals(X_train.values, y_train)
        sel = np.where(p < 0.05)[0]  # NaN p -> False
        if len(sel) == 0:
            return np.nan
        X_train, X_test = X_train.iloc[:, sel], X_test.iloc[:, sel]
        n_iter = 10
    else:
        n_iter = 15
    search = RandomizedSearchCV(RandomForestClassifier(random_state=0), PARAM_GRID, n_iter=n_iter,
                                scoring="balanced_accuracy", random_state=0)
    search.fit(X_train.values, y_train)
    return balanced_accuracy_score(y_test, search.best_estimator_.predict(X_test.values))
