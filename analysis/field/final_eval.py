import pandas as pd, numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix
U="../../data/field"
a1=pd.read_csv(f"{U}/annotation_annotator1.csv"); a2=pd.read_csv(f"{U}/annotation_annotator2.csv")
J=a1.columns[-1]; K=pd.read_csv(f"{U}/annotation_key.csv")
S=pd.read_csv(f"{U}/evaluator_scores.csv"); ST=pd.read_csv(f"{U}/sessions_matched.csv")
m={"uncorrected":0,"partially_corrected":1,"fully_corrected":2}
A=K.copy(); A["y1"]=a1[J].map(m).values; A["y2"]=a2[J].map(m).values
assert A.y1.notna().all() and A.y2.notna().all()
print("=== Accord inter-annotateurs (82 items) ===")
print("accord brut:",(A.y1==A.y2).mean().round(3),f"({(A.y1==A.y2).sum()}/82)")
print("kappa de Cohen:",round(cohen_kappa_score(A.y1,A.y2),3)," | kappa pondéré quadratique:",round(cohen_kappa_score(A.y1,A.y2,weights='quadratic'),3))
print(pd.crosstab(A.y1.rename("annot1"),A.y2.rename("annot2")))
dis=A[A.y1!=A.y2].merge(a1[["item","learner_sentence","reference_sentence"]],on="item")
print("désaccords:\n",dis[["item","learner_sentence","reference_sentence","y1","y2"]].to_string(index=False))
A["cons"]=(A.y1+A.y2)/2            # score ordinal moyen (0, .5, 1, 1.5, 2)
A["agree"]=A.y1==A.y2
D=A.merge(S,on=["user_id","session_idx"],how="left")
assert D.old_final.notna().all()
# ancien label dev57 (test-retest)
old_lab={"not_corrected":0,"partially_corrected":1,"corrected":2}
D["y_old_label"]=D.human_judgment.map(old_lab)
d57=D[D.group=="dev57"].dropna(subset=["y_old_label"])
print("\n=== Labels d'origine dev57 vs nouvelle annotation à l'aveugle (41 items) ===")
for c in ["y1","y2"]: print(f"  {c}: accord={(d57[c]==d57.y_old_label).mean():.3f}  kappa={cohen_kappa_score(d57[c],d57.y_old_label):.3f}")
EV={"Ancien (3 enc.+TinyKAN)":"old","MiniLM cosinus":"minilm_cos","MiniLM+KAN (nouveau)":"minilm_KAN-noBase","MiniLM+Linear":"minilm_Linear","BGE+KAN":"bge_KAN-noBase","BGE+Linear":"bge_Linear"}
def band(s,lo=0.15,hi=0.75): return np.where(s<lo,0,np.where(s<hi,1,2))
def fit_thr(s,y):
    g=np.round(np.arange(0.05,0.96,0.01),2); b=(-1,.15,.75)
    for lo in g:
        for hi in g[g>lo]:
            a=(band(s,lo,hi)==y).mean()
            if a>b[0]: b=(a,lo,hi)
    return b[1],b[2]
excl={"U22","U30","U31"}
sets={"TEST aug_nov (hors autrice/test, accord des 2 annot.)":D[(D.group=="aug_nov")&~D.user_id.isin(excl)&D.agree],
      "TEST aug_nov (hors autrice/test, tous)":D[(D.group=="aug_nov")&~D.user_id.isin(excl)],
      "TOUS 82 (accord des 2 annot.)":D[D.agree]}
dev=D[(D.group=="dev57")&D.agree]   # seuils appris ici (labels consensuels du dev)
rng=np.random.default_rng(0); rows=[]
for sname,T in sets.items():
    y=T.cons.values; yc=np.round(T.cons.values).astype(int)
    for name,p in EV.items():
        f=T[f"{p}_final"].values; r=T[f"{p}_raw"].values
        lo,hi=fit_thr(dev[f"{p}_final"].values,dev.cons.round().astype(int).values)
        rows.append(dict(set=sname,n=len(T),evaluator=name,spearman_final=spearmanr(f,y)[0],spearman_brut=spearmanr(r,y)[0],
                         acc_seuils_prod=(band(f)==yc).mean() if T.agree.all() else np.nan,
                         acc_seuils_dev=(band(f,lo,hi)==yc).mean() if T.agree.all() else np.nan, seuils_dev=f"{lo:.2f}/{hi:.2f}"))
R=pd.DataFrame(rows); pd.set_option("display.width",250); pd.set_option("display.float_format","{:.3f}".format)
print("\n=== Comparaison des Evaluators ===\n",R.to_string(index=False))
T=sets["TEST aug_nov (hors autrice/test, tous)"]; y=T.cons.values
print(f"\n=== Bootstrap apparié sur le TEST (n={len(T)}) : Δ vs ancien ===")
for p in ["minilm_KAN-noBase","minilm_Linear","minilm_cos","bge_KAN-noBase"]:
    for kind in ["final","raw"]:
        dd=[]
        for _ in range(5000):
            i=rng.integers(0,len(y),len(y))
            if len(set(y[i]))<2: continue
            dd.append(spearmanr(T[f"{p}_{kind}"].values[i],y[i])[0]-spearmanr(T[f"old_{kind}"].values[i],y[i])[0])
        print(f"  {p:18s} {kind:5s} Δρ={np.mean(dd):+.3f}  IC95 [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]")
Tc=sets["TEST aug_nov (hors autrice/test, accord des 2 annot.)"]
print("\nMatrice de confusion ancien (seuils prod.) sur TEST consensuel:\n",confusion_matrix(Tc.cons.round().astype(int),band(Tc.old_final.values),labels=[0,1,2]))
print("Matrice de confusion nouveau MiniLM+KAN:\n",confusion_matrix(Tc.cons.round().astype(int),band(Tc["minilm_KAN-noBase_final"].values),labels=[0,1,2]))
print("\nRépartition des labels consensuels TEST:",Tc.cons.round().astype(int).value_counts().sort_index().to_dict(),"| dev:",dev.cons.round().astype(int).value_counts().sort_index().to_dict())
R.to_csv("deployment_validation.csv",index=False); A.to_csv("annotations_merged.csv",index=False)
