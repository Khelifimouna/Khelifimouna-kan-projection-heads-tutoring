import pandas as pd, numpy as np, re, difflib
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from scipy.stats import spearmanr
A=pd.read_csv("annotations_merged.csv")
U="../../data/field"
S=pd.read_csv(f"{U}/evaluator_scores.csv")
D=A.merge(S,on=["user_id","session_idx"])
CONTR={"don't":"do not","doesn't":"does not","isn't":"is not","aren't":"are not","wasn't":"was not","weren't":"were not",
       "can't":"can not","won't":"will not","i'm":"i am","it's":"it is","i'll":"i will","l’ll":"i will","i’ll":"i will","dont":"do not","doesnt":"does not"}
def tok(s):
    s=str(s).lower().replace("’","'").replace("''","'")
    s=re.sub(r"[^\w\s'_]"," ",s)
    out=[]
    for w in s.split():
        out+=CONTR.get(w,w).split()
    return out
def edit_label(learner,source,reference):
    """0 = non corrigé, 1 = partiel, 2 = corrigé. Aucun paramètre appris :
    les 'sites d'erreur' sont les opérations qui transforment la phrase source en référence."""
    s,r,l=tok(source),tok(reference),tok(learner)
    if l==r: return 2, 1.0
    edits=[(i1,i2,j1,j2) for op,i1,i2,j1,j2 in difflib.SequenceMatcher(None,s,r,autojunk=False).get_opcodes() if op!="equal"]
    if not edits: return (2 if l==r else 1), 0.0
    # tokens de la référence correctement reproduits par l'apprenant (alignement apprenant↔référence)
    ok=set()
    for op,i1,i2,j1,j2 in difflib.SequenceMatcher(None,l,r,autojunk=False).get_opcodes():
        if op=="equal": ok.update(range(j1,j2))
    fixed=0
    for i1,i2,j1,j2 in edits:
        span=range(j1,j2)
        if len(span)==0:   # suppression : corrigée si les tokens source supprimés n'apparaissent plus dans l'apprenant
            fixed+= all(t not in l for t in s[i1:i2] if t!="___")
        else:
            fixed+= all(j in ok for j in span)
    frac=fixed/len(edits)
    if frac==0: return 0, frac
    if frac==1: return 2, frac
    return 1, frac
D["source"]=D.instruction_fr.str.extract(r'"([^"]+)"')[0]
res=[edit_label(l,s,r) for l,s,r in zip(D.learner_sentence,D.source,D.reference_sentence)]
D["edit_lab"]=[x[0] for x in res]; D["edit_frac"]=[x[1] for x in res]
def band(s,lo=0.15,hi=0.75): return np.where(s<lo,0,np.where(s<hi,1,2))
excl={"U22","U30","U31"}
for name,T in [("TEST aug_nov consensuel",D[(D.group=="aug_nov")&~D.user_id.isin(excl)&D.agree]),
               ("DEV dev57 consensuel",D[(D.group=="dev57")&D.agree]),("TOUS consensuel",D[D.agree])]:
    y=T.cons.round().astype(int).values
    print(f"\n== {name} (n={len(T)}) ==")
    for lab,pred in [("Ancien (seuils prod.)",band(T.old_final.values)),("Nouveau MiniLM+KAN (seuils prod.)",band(T["minilm_KAN-noBase_final"].values)),("Règle par sites d'erreur",T.edit_lab.values)]:
        print(f"  {lab:36s} accord={np.mean(pred==y):.3f}  kappa={cohen_kappa_score(pred,y):.3f}")
    # hybride : sites d'erreur + score sémantique KAN pour départager (ordre)
    hyb=T.edit_frac.values + 0.01*T["minilm_KAN-noBase_raw"].values
    print(f"  Spearman : ancien={spearmanr(T.old_final,T.cons)[0]:.3f} | nouveau={spearmanr(T['minilm_KAN-noBase_final'],T.cons)[0]:.3f} | sites={spearmanr(T.edit_frac,T.cons)[0]:.3f} | hybride={spearmanr(hyb,T.cons)[0]:.3f}")
T=D[D.agree]; print("\nConfusion règle (tous):\n",confusion_matrix(T.cons.round().astype(int),T.edit_lab,labels=[0,1,2]))
bad=T[T.edit_lab!=T.cons.round().astype(int)]
print("Erreurs de la règle:\n",bad[["item","learner_sentence","reference_sentence","cons","edit_lab","edit_frac"]].to_string(index=False))
D.to_csv("deployment_with_edit_rule.csv",index=False)
