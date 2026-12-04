# Simple rule baselines (exact match, token/char edit distance) on the 74 annotated items.
# Input: ext_merged.csv (annotated items, available on request; not public).
import pandas as pd, numpy as np, re
from sklearn.metrics import cohen_kappa_score as K, balanced_accuracy_score as BA
d=pd.read_csv("ext_merged.csv")
_C={"don't":"do not","doesn't":"does not","didn't":"did not","isn't":"is not","aren't":"are not","dont":"do not"}
def tok(s):
    s=re.sub(r"[^\w\s'_]"," ",str(s).lower().replace("’","'")); o=[]
    for w in s.split(): o+=_C.get(w,w).split()
    return o
def lev(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[j-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
def exact(r):
    a,s,f=tok(r.answer),tok(r.source),tok(r.reference)
    return 2 if a==f else (0 if a==s else 1)
def edit(r, unit):
    a,s,f=tok(r.answer),tok(r.source),tok(r.reference)
    if unit=="chr": a,s,f=" ".join(a)," ".join(s)," ".join(f)
    da,ds=lev(a,f),lev(s,f)
    return 2 if da==0 else (0 if da>=ds else 1)
d["exact"]=d.apply(exact,axis=1); d["edit_tok"]=d.apply(lambda r: edit(r,"tok"),axis=1); d["edit_chr"]=d.apply(lambda r: edit(r,"chr"),axis=1)
d["cons"]=d.cons.astype(int)
rng=np.random.default_rng(0)
for sp in ["dev","test"]:
    s=d[d.split==sp]
    for m in ["form","llm","exact","edit_tok","edit_chr"]:
        bs=[]
        idx=np.arange(len(s))
        for _ in range(4000):
            i=rng.choice(idx,len(idx)); 
            try: bs.append(K(s.cons.values[i],s[m].values[i]))
            except: pass
        print(sp,m,"kappa %.3f acc %.3f bal %.3f CI"%(K(s.cons,s[m]),(s.cons==s[m]).mean(),BA(s.cons,s[m])),np.nanpercentile(bs,[2.5,97.5]).round(2))
t=d[d.split=="test"]
for m in ["exact","edit_tok","edit_chr"]: print(m); print(pd.crosstab(t.cons,t[m]))
print("diffs form vs edit_tok (all):",(d.form!=d.edit_tok).sum(), " test:",(t.form!=t.edit_tok).sum())
print(t[t.form!=t.edit_tok][["source","reference","answer","cons","form","edit_tok"]].to_string())
