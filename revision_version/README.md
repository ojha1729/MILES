# Revision version

Data are not part of this repository. Place the original data download in a `MILES_data/` folder next to `univariate_classifier.py`
(`code_for_analysis/metabolite_gene_per_cell_type/`). It must contain `batch_corrected/`, `named_metab_fitting/` and `preprocessing_eda_files/`.

## Python setup
The scripts import each other across folders. From `revision_version/code_for_analysis/` run:

    export PYTHONPATH=$PWD/metabolite_gene_per_cell_type:$PWD/metabolite_cell_type_association:$PWD/kl_classification:$PWD/revision_analyses

## Analyses (`code_for_analysis/`)
| Folder | Contents |
|---|---|
| `metabolite_gene_per_cell_type/` | Vectorized, local `univariate_classifier.py` (percentile argument), `run_univariate.py`, `compare_quantiles.py`, `compare_quantiles_topk.py` (percentile sensitivity), `fdr_hub_comparison.py`, `check_named_hubs.py` (hubs under FDR), `review_analysis.ipynb`. `results_extraction_univariate_runs.ipynb` is unchanged from the original version. |
| `metabolite_cell_type_association/` | Random Forest with the new reporting rule: `rf_pipeline.py` (modes null, real, bulk, prop, conf, consolidate), `rf_reference.py`/`rf_verify.py` (equivalence with scikit-learn), `rf_accuracy_summary.py`, `rf_null_summary.py`, `rf_newreal_summary.py`, `rf_new_rule_analysis.py`, `predictable_analysis.py`, `build_fig4_tables.py`, `build_S6_S9.py` (Tables S6 and S9), `recheck_old_vs_new.py`, `make_s6_row_map.py`. |
| `kl_classification/` | `kl_classification_bulk_ct.py` and `res_Extract_kl_classifier.ipynb` are unchanged from the original version (the KL classifiers were not re-run). `kl_proptest.py` and `kl_quantile_sensitivity.py` are new (percentile sensitivity of the KL associations). |
| `revision_analyses/` | `site_confounding.py` (site effect), `residualized_celltype_proportion_ttest.py` (cell-type proportion adjustment), `sig_set_stability.py` and `sig_set_consensus.py` (stability of the selected gene set). |

Order for the accuracy analysis: `rf_pipeline.py` (null, real, bulk, prop, conf), `rf_pipeline.py consolidate`, `predictable_analysis.py`, `build_fig4_tables.py`, `build_S6_S9.py`, `recheck_old_vs_new.py`.

## Figures (`codes_for_figures/`)
- `figure1.Rmd` to `figure5.Rmd` are the original per-figure code. They are still used for panels that were not changed (all of Figures 1 and 3, the remaining panels of Figures 2, 4 and 5).
- Revision scripts for the changed panels: `figure2A_logscale.py` (Figure 2A, log scale), `figure2B_full.py` (Figure 2B with marginal histograms), `figure4A_heatmap.R` (Figure 4A heatmap from the new accuracy table), `figure5E_venn.R` (Figure 5E Venn diagram).

## Needed from outside the repository
- The data download described above, and the supplementary workbook `Additional file 2.xlsx` (Tables S6 and S8, read by `rf_new_rule_analysis.py`, `sig_set_stability.py` and `build_S6_S9.py`).
- Original cluster outputs, only for comparisons with the previous reporting rule: `classification_results_100_runs/` and `classification_results_random/`.
- `rf_s6_row_to_metab.npy` (map from rows of the old Table S6 to metabolite IDs), read by `rf_new_rule_analysis.py` and `recheck_old_vs_new.py`. Create it with `python make_s6_row_map.py` (in `metabolite_cell_type_association/`, run from the folder that holds `Additional file 2.xlsx`). Two rows (PC(33:1)) are ambiguous and map to the same ID.
