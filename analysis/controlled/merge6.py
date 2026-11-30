import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
U=sys.argv[1]
v1=pd.read_csv(f"{U}/runs_v1_frozen_silver_e2e.csv"); v3=pd.read_csv(f"{U}/runs_v3_ablation_frozen.csv"); v4=pd.read_csv(f"{U}/runs_v4_generalisation.csv")
v4["regime"]="R1-gold"; v4.loc[v4["head"]=="Cos-full","head"]="Cos-384"
old=pd.concat([v1[(v1["head"]!="KAN-B")&(v1.regime!="R3-e2e")],v3],ignore_index=True)
allf=pd.concat([old,v4],ignore_index=True)
runs=allf[allf.seed>=0]
T=["sts12","sts13","sts14","sts15","sts16","sickr"]
pd.set_option("display.width",250); pd.set_option("display.float_format","{:.4f}".format)
heads=["Linear","MLP","SiLU-Lin","KAN-B","KAN-noBase","KAN-RBF"]
for reg in ["R1-gold","R2-silver"]:
  for met in ["stsb_test_S","transfer_S"]:
    p=allf[allf.regime==reg].pivot_table(index=["encoder","d"],columns="head",values=met,aggfunc="mean")
    print(f"\n== {reg} {met} =="); print(p[[c for c in ["Cos-384"]+heads if c in p.columns]].to_string())
def diffs(df,A,B,met):
  out=[]
  for _,s in df.groupby(["regime","encoder","d"]):
    x=s[s["head"]==A].sort_values("seed")[met].values; y=s[s["head"]==B].sort_values("seed")[met].values
    if len(x)==len(y)>1: out+=list(x-y)
  return np.array(out)
rows=[]
for scope,df in [("R1 (6 encodeurs)",runs[runs.regime=="R1-gold"]),("R1+R2 (tout)",runs)]:
  for A,B in [("KAN-noBase","Linear"),("KAN-B","Linear"),("KAN-RBF","Linear"),("SiLU-Lin","Linear"),("MLP","Linear"),
              ("KAN-noBase","MLP"),("KAN-B","MLP"),("KAN-RBF","MLP"),("KAN-noBase","SiLU-Lin"),("KAN-B","SiLU-Lin"),("KAN-noBase","KAN-B")]:
    for met in ["stsb_test_S","transfer_S"]:
      d=diffs(df,A,B,met)
      rows.append(dict(scope=scope,A=A,B=B,metric=met,n=len(d),diff=d.mean(),wins=int((d>0).sum()),p=wilcoxon(d).pvalue))
R=pd.DataFrame(rows)
def holm(p):
  p=np.asarray(p);m=len(p);o=np.argsort(p);a=np.empty(m);r=0
  for k,i in enumerate(o): r=max(r,(m-k)*p[i]); a[i]=min(1,r)
  return a
R["p_holm"]=holm(R.p.values)
print("\n== Tests agrégés (Wilcoxon, Holm sur toute la famille) ==")
print(R.to_string(index=False))
# KAN-noBase-128 vs Cos-384 transfert, par encodeur (R1)
print("\n== KAN-noBase d=128 vs cosinus pleine dimension (R1) ==")
r1=allf[allf.regime=="R1-gold"]
for enc,s in r1.groupby("encoder"):
  c=s[(s["head"]=="Cos-384")&(s.d==128)]; k=s[(s["head"]=="KAN-noBase")&(s.d==128)]
  print(f"{enc:11s} transfert cos={c.transfer_S.mean():.4f} kan={k.transfer_S.mean():.4f} ({(k.transfer_S>c.transfer_S.mean()).sum()}/5) | STSb cos={c.stsb_test_S.mean():.4f} kan={k.stsb_test_S.mean():.4f}")
R.to_csv("final_aggregate_tests.csv",index=False)
allf.groupby(["regime","encoder","d","head"])[["stsb_test_S","transfer_S"]+[f"{k}_S" for k in T]].agg(["mean","std"]).to_csv("final_frozen_summary.csv")
