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
from multiprocessing import Pool

import multiprocessing

num_cpu = multiprocessing.cpu_count()

import warnings
warnings.filterwarnings('ignore')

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

## reading the dataframe of the corresponding cell type 

X = pd.read_csv("%sbatch_corrected/saturate_genes/bulk_scaled.csv"%(folder_path))

pca = PCA(n_components=20)
principalComponents = pca.fit_transform(X)
X1 = pd.DataFrame(data = principalComponents)

pca = PCA(n_components=50)
principalComponents = pca.fit_transform(X)
X2 = pd.DataFrame(data = principalComponents)


clf = RandomForestClassifier()

param_grid = {
    'n_estimators': [5, 10, 20, 50],
    'max_depth': [2,4,6,8]
}

test_accuracy_all_20 = []
test_accuracy_all_50 = []
test_accuracy_all_sig = []

test_accuracy_all_20_pc = []
test_accuracy_all_50_pc = []

for m in range(0,metab_df_selected.shape[1]):
    metab_name = metab_df_selected.columns[m]
    metab = metab_df_selected.iloc[:,m]
    threshold = np.quantile(metab,0.75)
    y = np.where(metab >threshold, 1, 0)
    
    test_accuracy_20 = []
    test_accuracy_50 = []
    test_accuracy_sig = []
    
    test_accuracy_20_pc = []
    test_accuracy_50_pc = []
    
    def single_run(nrun):
        X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3, random_state=nrun)
        p_val= []
        for i in range(0,X_train.shape[1]):
            v = X_train.iloc[:,i]

            vec1 = v*Y_train
            vec1 = vec1[vec1!=0]

            vec2 = v*(1-Y_train)
            vec2 = vec2[vec2!=0]

            t_test_i, p_val_i = stats.ttest_ind(vec1, vec2, equal_var=False)
            p_val.append(p_val_i)

        df = pd.DataFrame({"p_val":p_val, "genes": X_train.columns})
        df = df.sort_values(by = "p_val")

        selected_genes_20 = df['genes'][0:20].to_list()
        selected_genes_50 = df['genes'][0:50].to_list()
        selected_genes_sig = df[df['p_val'] < 0.05]['genes'].to_list()

        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)

        ## 20 genes
        X_train1 = X_train.loc[:,selected_genes_20].values
        X_test1 = X_test.loc[:,selected_genes_20].values
        grid_clf.fit(X_train1, Y_train)
        Y_pred = grid_clf.best_estimator_.predict(X_test1)

        test_accuracy_20 = balanced_accuracy_score(Y_test, Y_pred)



        ## 50 genes
        
        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)        
        X_train2 = X_train.loc[:,selected_genes_50].values
        X_test2 = X_test.loc[:,selected_genes_50].values

        grid_clf.fit(X_train2, Y_train)
        Y_pred = grid_clf.best_estimator_.predict(X_test2)

        test_accuracy_50= balanced_accuracy_score(Y_test, Y_pred)



        ## All significant genes
        
        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)
        X_train3 = X_train.loc[:,selected_genes_sig].values
        X_test3 = X_test.loc[:,selected_genes_sig].values

        grid_clf.fit(X_train3, Y_train)
        Y_pred = grid_clf.best_estimator_.predict(X_test3)

        test_accuracy_sig = balanced_accuracy_score(Y_test, Y_pred)


        ## 20 PCs
        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)

        X_train, X_test, Y_train, Y_test = train_test_split(X1, y, test_size=0.3, random_state=nrun)

        grid_clf.fit(X_train, Y_train)
        Y_pred = grid_clf.best_estimator_.predict(X_test)

        test_accuracy_20_pc = balanced_accuracy_score(Y_test, Y_pred)



        ## 50 PCs

        grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)  

        X_train, X_test, Y_train, Y_test = train_test_split(X2, y, test_size=0.3, random_state=nrun)

        grid_clf.fit(X_train, Y_train)
        Y_pred = grid_clf.best_estimator_.predict(X_test)

        test_accuracy_50_pc= balanced_accuracy_score(Y_test, Y_pred)

        return test_accuracy_20,test_accuracy_50,test_accuracy_sig,test_accuracy_20_pc,test_accuracy_50_pc   

    pool = Pool(processes = num_cpu)
    result = pool.map(single_run, range(0,100))
    
    test_accuracy_20 = [res[0] for res in result]
    test_accuracy_50 = [res[1] for res in result]
    test_accuracy_sig = [res[2] for res in result]
    test_accuracy_20_pc = [res[3] for res in result]
    test_accuracy_50_pc = [res[4] for res in result]

    test_accuracy_all_20.append(test_accuracy_20)
    test_accuracy_all_50.append(test_accuracy_50)
    test_accuracy_all_sig.append(test_accuracy_sig)

    test_accuracy_all_20_pc.append(test_accuracy_20_pc)
    test_accuracy_all_50_pc.append(test_accuracy_50_pc)       
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_20_genes_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all_20, file) 
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_50_genes_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all_50, file) 
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_sig_genes_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all_sig, file) 
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_20_pc_genes_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all_20_pc, file) 
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_50_pc_genes_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all_50_pc, file) 



### ct prop #####

X = pd.read_csv("%sbatch_corrected/rna_seq_processed/bmac_proportion_df.csv"%(folder_path))


clf = RandomForestClassifier()

param_grid = {
    'n_estimators': [5, 10, 20, 50],
    'max_depth': [2,4,6,8]
}

test_accuracy_all = []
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
    res = pool.map(single_run, range(0,100))
    test_accuracy_all.append(res)
    
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_ctprop_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all, file) 


### confounders ####

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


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

test_accuracy_all = []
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
    res =pool.map(single_run, range(0,100))
    test_accuracy_all.append(res)
       
with open("%s/named_metab_fitting/classification_results_100_runs/bulk_ct_prop/scores_confounders_metab_set_%s.pkl"%(folder_path,metab_index), 'wb') as file: 

    pickle.dump(test_accuracy_all, file) 



