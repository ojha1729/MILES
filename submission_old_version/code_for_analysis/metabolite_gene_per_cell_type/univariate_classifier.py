
import pandas as pd
import scipy.stats as stats
import numpy as np
import sys

import statsmodels.stats.multitest as fdr

c = int(sys.argv[1])-1

folder_path = "/storage/coda1/p-ssinha338/0/oabhishek3/MILES/"
meta_data = pd.read_csv("%sbatch_corrected/rna_seq_processed/bmac_meta_data.csv"%folder_path)
cell_types = meta_data['celltype'].unique()

metab_final = pd.read_csv("%sbatch_corrected/saturate_metabolites/named_metab_saturated_1000.csv"%folder_path)

ct = cell_types[c]
X = pd.read_csv("%sbatch_corrected/saturate_genes/scaled_data_%s.csv"%(folder_path,ct))


# pval_df = pd.DataFrame(columns = metab_final.columns, index = X.columns)
# tval_df = pd.DataFrame(columns = metab_final.columns, index = X.columns)

names = []

stat = []
pval = []

for m in range(0,metab_final.shape[1]):
    
    metab_name = metab_final.columns[m]
    metab_vec = metab_final.iloc[:,m]
    threshold = np.quantile(metab_vec,0.75)
    y = np.where(metab_vec >threshold, 1, 0)
#     gene_vec = X.iloc[:,i]
#     threshold = np.quantile(gene_vec,0.75)
#     y = np.where(gene_vec >threshold, 1, 0)
    
#     pval = []
#     tval = []

    for i in range(0,X.shape[1]):
        
#         metab_name = metab_final.columns[m]
#         v = metab_final.iloc[:,m]
 
        v = X.iloc[:,i]
    
        vec1 = v*y
        vec1 = vec1[vec1!=0]

        vec2 = v*(1-y)
        vec2 = vec2[vec2!=0]

        t_test_i, p_val_i = stats.ttest_ind(vec1, vec2, equal_var=False)
        
        names.append("%s_%s"%(X.columns[i],metab_name))
        pval.append(p_val_i)
        stat.append(t_test_i)

#     pval_df[metab_name] = pval
#     tval_df[metab_name] = tval


pval_adj = fdr.multipletests(pvals = pval, method = 'fdr_bh', alpha=0.05)[1]

res_df = pd.DataFrame({'pair':names,'stat':stat,
                       'pval_adj':pval_adj,'pval':pval})
                      
res_df.to_csv("%s/named_metab_fitting/univariate_results/metab_binary_univariate_res_%s.csv"%(folder_path,ct))

