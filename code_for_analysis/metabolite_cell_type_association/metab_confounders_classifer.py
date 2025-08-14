import numpy as np

from sklearn.metrics import r2_score, explained_variance_score, balanced_accuracy_score
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
import pickle
import scipy.stats as stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV as RSCV

from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline

from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

metab_index = int(sys.argv[1]) - 1

## reading the meta data for cell type names and defining the cell type as ct
folder_path = "/storage/coda1/p-ssinha338/0/oabhishek3/MILES/"
meta_data = pd.read_csv("%sbatch_corrected/rna_seq_processed/bmac_meta_data.csv"%folder_path)


data_path = "/storage/home/hcoda1/6/oabhishek3/p-ssinha338-0/MILES/batch_corrected/saturate_genes"

## reading the dataframe of all metabolites and selecting the metabolites for the given set (metab_index)

metab_final = pd.read_csv("%sbatch_corrected/saturate_metabolites/named_metab_saturated_1000.csv"%folder_path)

metab_split = np.split(metab_final.columns,np.arange(0,1000,3))[1:]
selected_metab = metab_split[metab_index].to_list()

metab_df_selected = metab_final[selected_metab]

df_confounders = pd.read_csv(f"{folder_path}batch_corrected/transformed_data/named_df_confounders_1000.csv").drop(['Sample ID','bmi','cluster'],axis=1)
df_confounders['site'] = df_confounders['site'].astype('object')

X = df_confounders.copy()

encoder = OneHotEncoder(sparse_output=False)
one_hot_encoded_array = encoder.fit_transform(X[['sex','type','site']])
one_hot_encoded_df = pd.DataFrame(one_hot_encoded_array, columns=encoder.get_feature_names_out(['sex','type','site']))
X = one_hot_encoded_df.copy()

clf = RandomForestClassifier()

param_grid = {
    'n_estimators': [5, 10, 20, 50],
    'max_depth': [2,4,6,8]
}

# test_accuracy_all = []
# for m in range(0,metab_df_selected.shape[1]):
#     metab = metab_df_selected.iloc[:,m]
#     threshold = np.quantile(metab,0.75)
#     y = pd.DataFrame({"y": np.where(metab >threshold, 1, 0)})
    
#     test_accuracy = []
#     for k in range(0,20):
#         X_train, X_test, Y_train, Y_test = train_test_split(X.values, y.values, test_size=0.3)
              
#         grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, n_iter = 15, scoring = "balanced_accuracy",random_state=0)
        
#         grid_clf.fit(X_train, Y_train)

#         Y_pred = grid_clf.best_estimator_.predict(X_test)
#         test_accuracy.append(balanced_accuracy_score(Y_test, Y_pred))
    
#     test_accuracy_all.append(np.median(test_accuracy))
    
    
    
    
    
# acc_df = pd.DataFrame({'metab':metab_df_selected.columns, 'Test accuracy': test_accuracy_all})
# acc_df.to_csv("%s/named_metab_fitting/classification_results/confounders/test_scores_ctprop_%s.csv"%(folder_path,metab_index), index=None)


for m in range(0,metab_df_selected.shape[1]):
    metab = metab_df_selected.iloc[:,m]
    threshold = np.quantile(metab,0.75)
    y = pd.DataFrame({"y": np.where(metab >threshold, 1, 0)})
    
    def single_run(nrun):
        X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3, random_state=nrun)
        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, n_iter = 15, scoring = "balanced_accuracy",random_state=0)
        
        grid_clf.fit(X_train, Y_train)

        Y_pred = grid_clf.best_estimator_.predict(X_test)
        test_accuracy = balanced_accuracy_score(Y_test, Y_pred)
        return test_accuracy 

    pool = Pool(processes = num_cpu)
    test_accuracy_all = pool.map(single_run, range(0,100))
       
with open("%s/named_metab_fitting/classification_results_100_runs/confounders/scores_20_genes_ct_%s_metab_set_%s.pkl"%(folder_path,ct,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all, file) 

