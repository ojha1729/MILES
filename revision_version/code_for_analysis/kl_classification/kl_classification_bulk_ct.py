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

kl_val = int(sys.argv[1])
ct_num = int(sys.argv[2])


df_confounders = pd.read_csv("/storage/coda1/p-ssinha338/0/oabhishek3/MILES/named_metab_fitting/df_confounders_merged.csv")

folder_path = "/storage/coda1/p-ssinha338/0/oabhishek3/MILES/"
meta_data = pd.read_csv("%sbatch_corrected/rna_seq_processed/bmac_meta_data.csv"%folder_path)
cell_types = meta_data['celltype'].unique()
ct = cell_types[ct_num]

param_grid = {
    'n_estimators': [5, 10, 20, 50],
    'max_depth': [2,4,6,8]
}


y = np.where(df_confounders['KL score'] == kl_val,1,0)

# reading the dataframe of the corresponding cell type 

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

pca = PCA(n_components=20)
principalComponents = pca.fit_transform(X)
X1 = pd.DataFrame(data = principalComponents)

pca = PCA(n_components=50)
principalComponents = pca.fit_transform(X)
X2 = pd.DataFrame(data = principalComponents)

test_accuracy_20 = []
test_accuracy_50 = []
test_accuracy_sig = []

test_accuracy_pc_20 = []
test_accuracy_pc_50 = []

for k in range(0,25):
    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)
    
    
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
        
    
    ## 20 genes
    
    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)
        
    X_train1 = X_train.loc[:,selected_genes_20].values
    X_test1 = X_test.loc[:,selected_genes_20].values
    grid_clf.fit(X_train1, Y_train)
    Y_pred = grid_clf.best_estimator_.predict(X_test1)

    test_accuracy_20.append(balanced_accuracy_score(Y_test, Y_pred))
    
    ## 50 genes
    
    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0) 
    
    X_train2 = X_train.loc[:,selected_genes_50].values
    X_test2 = X_test.loc[:,selected_genes_50].values

    grid_clf.fit(X_train2, Y_train)
    Y_pred = grid_clf.best_estimator_.predict(X_test2)

    test_accuracy_50.append(balanced_accuracy_score(Y_test, Y_pred))
    
    ## All significant genes
    
    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)
    
    X_train3 = X_train.loc[:,selected_genes_sig].values
    X_test3 = X_test.loc[:,selected_genes_sig].values

    grid_clf.fit(X_train3, Y_train)
    Y_pred = grid_clf.best_estimator_.predict(X_test3)

    test_accuracy_sig.append(balanced_accuracy_score(Y_test, Y_pred))

     ## 20 PCs
        
    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)
            
    X_train, X_test, Y_train, Y_test = train_test_split(X1, y, test_size=0.3)

    grid_clf.fit(X_train, Y_train)
    Y_pred = grid_clf.best_estimator_.predict(X_test)

    test_accuracy_pc_20.append(balanced_accuracy_score(Y_test, Y_pred))



 ## 50 PCs

    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, scoring = "balanced_accuracy",random_state=0)  

    X_train, X_test, Y_train, Y_test = train_test_split(X2, y, test_size=0.3)

    grid_clf.fit(X_train, Y_train)
    Y_pred = grid_clf.best_estimator_.predict(X_test)

    test_accuracy_pc_50.append(balanced_accuracy_score(Y_test, Y_pred))

acc_df = pd.DataFrame({'type':"bulk",'20': np.median(test_accuracy_20),
                      '50':np.median(test_accuracy_50),
                      'sig': np.median(test_accuracy_sig),
                      '20_pc': np.median(test_accuracy_pc_20),
                      '50_pc': np.median(test_accuracy_pc_50)}, index = range(0,1))

acc_df.to_csv(f"kl_classification_res/kl_{kl_val}_bulk.csv",index = None)


### ct prop #####

X = pd.read_csv("%sbatch_corrected/rna_seq_processed/bmac_proportion_df.csv"%(folder_path))
y = np.where(df_confounders['KL score'] == kl_val,1,0)

clf = RandomForestClassifier()

param_grid = {
    'n_estimators': [5, 10, 20, 50],
    'max_depth': [2,4,6,8]
}

test_accuracy = []
for k in range(0,25):
    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)

    grid_clf = RSCV(RandomForestClassifier(random_state=0), param_grid, n_iter = 15, scoring = "balanced_accuracy",random_state=0)

    grid_clf.fit(X_train, Y_train)

    Y_pred = grid_clf.best_estimator_.predict(X_test)
    test_accuracy.append(balanced_accuracy_score(Y_test, Y_pred))
    
    
    
    
    
acc_df = pd.DataFrame({'type':"ct_prop", 'acc':np.median(test_accuracy)}, index = range(0,1))
acc_df.to_csv(f"kl_classification_res/kl_{kl_val}_ct_prop.csv",index = None)



