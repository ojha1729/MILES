import numpy as np, pandas as pd
import univariate_classifier as uc
from check_named_hubs import names
D=f"{uc.FOLDER}named_metab_fitting/rf_rerun/"; CTS=uc.CELL_TYPES
ids=pd.read_csv(f"{uc.FOLDER}batch_corrected/saturate_metabolites/named_metab_saturated_1000.csv",nrows=0).columns.tolist()
nm=names.drop_duplicates("metab").set_index("metab").reindex(ids)
p=pd.read_csv(f"{D}predictable_pvalues.csv")
def means(f): return pd.read_csv(f).drop_duplicates(["metabolite_id"]).set_index("metabolite_id")["mean"].reindex(ids)
real=pd.read_csv(f"{D}summary_real_newreal.csv").set_index(["metabolite_id","cell_type"])["mean"].unstack().reindex(index=ids,columns=CTS)
ep=p[p.model.isin(CTS)].pivot(index="metabolite_id",columns="model",values="empirical_p").reindex(index=ids,columns=CTS)
ex={}
for k,f in [("Bulk","bulk"),("CT Proportion","prop"),("Confounders","conf")]:
    ex[k]=means(f"{D}summary_{f}_newreal.csv")
    ex[k+" emp p"]=p[p.model==f].drop_duplicates("metabolite_id").set_index("metabolite_id")["empirical_p"].reindex(ids)
# ---- S6: full table, de-duplicated, with per-cell-type empirical p
s6=pd.read_excel("supplementary_tables/predictable_metabolites_full.xlsx").drop(columns=["confounder_mean","confounder_emp_p"])
cnt=["count_significant_p05","count_highly_predictable_0.57","category"]
base_cols=[c for c in s6.columns if c not in cnt]
for k in ["Bulk","CT Proportion","Confounders"]: s6[k]=s6.metabolite_id.map(ex[k])
for c in CTS: s6[c+" emp p"]=s6.metabolite_id.map(ep[c])
for k in ["Bulk","CT Proportion","Confounders"]: s6[k+" emp p"]=s6.metabolite_id.map(ex[k+" emp p"])
order=base_cols+["Bulk","CT Proportion","Confounders"]+[c+" emp p" for c in CTS]+["Bulk emp p","CT Proportion emp p","Confounders emp p"]+cnt
s6=s6[order]
s6.insert(0,"formula",s6.metabolite_id.map(nm["formula"]))
s6=s6.drop(columns="metabolite_id").rename(columns={"metabolite_name":"name"})
s6.to_excel("supplementary_tables/Table_S6_new.xlsx",index=False)
# ---- S9: KL2/KL4-associated metabolites (by ID, 75th pct, p<0.05) with new accuracies
import kl_proptest as kp
metab=pd.read_csv(kp.METAB_FILE); kl=pd.read_csv(kp.KL_FILE)["KL score"].values
base=kp.kl_pvalues(0.75,metab=metab,kl=kl)
sel=base[(base.KL2<0.05)|(base.KL4<0.05)].index
s8=pd.read_excel("Additional file 2.xlsx",sheet_name="Table S8").drop_duplicates(["metabolite name","metabolite formula"]).set_index(["metabolite name","metabolite formula"])["Refined Class Name"]
rows=[]
for i in sel:
    d={"metabolite_id":i,"formula":nm.loc[i,"formula"],"name":nm.loc[i,"name"],
       "Class":s8.get((nm.loc[i,"name"],nm.loc[i,"formula"]),np.nan),
       "KL2 vs rest p":base.loc[i,"KL2"],"KL4 vs rest p":base.loc[i,"KL4"]}
    for c in CTS: d[c]=real.loc[i,c]
    for k in ex: d[k]=ex[k][i]
    for c in CTS: d[c+" emp p"]=ep.loc[i,c]
    d["n_cell_types_sig"]=int((ep.loc[i]<0.05).sum())
    d["CD14 predictable (p<0.05, conf p>=0.05)"]=bool(ep.loc[i,"CD14 Mono"]<0.05 and ex["Confounders emp p"][i]>=0.05)
    d["In Fig 5E overlap (KL-4)"]=bool(d["CD14 predictable (p<0.05, conf p>=0.05)"] and base.loc[i,"KL4"]<0.05)
    rows.append(d)
s9=pd.DataFrame(rows).sort_values(["In Fig 5E overlap (KL-4)","CD14 Mono emp p"],ascending=[False,True])
means=CTS+["Bulk","CT Proportion","Confounders"]
pc=[c+" emp p" for c in means]
cols=["formula","name","Class","KL2 vs rest p","KL4 vs rest p"]+means+pc+["n_cell_types_sig","CD14 predictable (p<0.05, conf p>=0.05)","In Fig 5E overlap (KL-4)"]
s9=s9[cols+["metabolite_id"]]
s9.drop(columns="metabolite_id").to_excel("supplementary_tables/Table_S9_new.xlsx",index=False)
o=s9[s9["In Fig 5E overlap (KL-4)"]]
print(s6.shape,s9.shape,len(o),o.name.tolist())
# ---- colour highly predictable cells (mean >= 0.565, p < 0.05, confounder mean < 0.565) pink in S6
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
f="supplementary_tables/Table_S6_new.xlsx"; wb=load_workbook(f); ws=wb.active
hdr=[c.value for c in ws[1]]; pink=PatternFill("solid",start_color="F8BBD0",end_color="F8BBD0")
n=0
for r in range(2,ws.max_row+1):
    cm=ws.cell(r,hdr.index("Confounders")+1).value
    for ct in CTS:
        m=ws.cell(r,hdr.index(ct)+1).value; pv=ws.cell(r,hdr.index(ct+" emp p")+1).value
        if m>=0.565 and pv<0.05 and cm<0.565: ws.cell(r,hdr.index(ct)+1).fill=pink; n+=1
for r in range(2,ws.max_row+1):
    for j,h in enumerate(hdr,1):
        v=ws.cell(r,j).value
        if isinstance(v,float):
            ws.cell(r,j).value=round(v,4) if h.endswith("emp p") else round(v,2)
ws.freeze_panes="C2"; wb.save(f); print("pink cells:",n)

# ---- S9 formatting: pink = significant (emp p<0.05) accuracy and p cells; orange KL2 p<0.05; light green KL4 p<0.05; round
import math
f9="supplementary_tables/Table_S9_new.xlsx"; wb=load_workbook(f9); ws=wb.active
h=[c.value for c in ws[1]]; pk=PatternFill("solid",start_color="F8BBD0",end_color="F8BBD0")
og=PatternFill("solid",start_color="FFCC80",end_color="FFCC80"); gr=PatternFill("solid",start_color="C8E6C9",end_color="C8E6C9")
trunc=lambda v:round(v,4)
for r in range(2,ws.max_row+1):
    for m in means:
        j=h.index(m)+1; jp=h.index(m+" emp p")+1
        if ws.cell(r,jp).value<0.05: ws.cell(r,j).fill=pk; ws.cell(r,jp).fill=pk
    for k,fill in (("KL2 vs rest p",og),("KL4 vs rest p",gr)):
        j=h.index(k)+1
        if ws.cell(r,j).value<0.05: ws.cell(r,j).fill=fill
    for j,name in enumerate(h,1):
        v=ws.cell(r,j).value
        if isinstance(v,float): ws.cell(r,j).value=trunc(v) if name.endswith("p") else round(v,2)
ws.freeze_panes="D2"; wb.save(f9); print("S9 saved",ws.max_row-1,"rows")
