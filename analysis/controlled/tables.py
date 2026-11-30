import pandas as pd, numpy as np, sys
from scipy.stats import wilcoxon
U=sys.argv[1]; OUT="./"
v1=pd.read_csv(f"{U}/runs_v1_frozen_silver_e2e.csv"); v3=pd.read_csv(f"{U}/runs_v3_ablation_frozen.csv")
v4=pd.read_csv(f"{U}/runs_v4_generalisation.csv"); v6=pd.read_csv(f"{U}/runs_v6_strong_baselines.csv")
e2e=pd.read_csv(f"{U}/runs_v3_e2e.csv"); dep=pd.read_csv(f"{U}/deployment_cost_v5.csv")
v4["regime"]="R1-gold"; v4.loc[v4["head"]=="Cos-full","head"]="Cos-384"
fz=pd.concat([v1[(v1["head"]!="KAN-B")&(v1.regime!="R3-e2e")],v3,v4],ignore_index=True)
ENC={"minilm":"MiniLM","minilmFT":"MiniLM-FT","bge":"BGE-small","e5-small":"E5-small","gte-small":"GTE-small","mpnet-base":"MPNet-base"}
def f(x): return f"{x:.3f}"
# ---------- Table: frozen R1, six encoders, d=128 and d=64
def frozen_table(d):
    H=["Cos-384","Linear","MLP","SiLU-Lin","KAN-B","KAN-RBF","KAN-noBase"]
    r=fz[(fz.regime=="R1-gold")&(fz.d==d)]
    rows=[]
    for enc in ["minilm","minilmFT","bge","e5-small","gte-small","mpnet-base"]:
        s=r[r.encoder==enc]; cells=[]
        for met in ["stsb_test_S","transfer_S"]:
            vals={h:s[s["head"]==h][met].mean() for h in H}
            best=max(v for k,v in vals.items() if k!="Cos-384")
            cells.append(" & ".join((r"\textbf{"+f(vals[h])+"}") if (h!="Cos-384" and abs(vals[h]-best)<1e-9) else f(vals[h]) for h in H))
        rows.append(f"{ENC[enc]} & "+cells[0]+r" \\"+"\n"+r" & "+cells[1]+r" \\")
    return rows
for d in [128,64]:
    rows=frozen_table(d)
    open(OUT+f"tab_frozen_d{d}.tex","w").write("\n".join(r.replace("\n",f"\n") for r in rows))
# ---------- aggregate tests R1 six encoders
r1=fz[(fz.regime=="R1-gold")&(fz.seed>=0)]
def diffs(df,A,B,met,by):
    out=[]
    for _,s in df.groupby(by):
        x=s[s["head"]==A].sort_values("seed")[met].values; y=s[s["head"]==B].sort_values("seed")[met].values
        if len(x)==len(y)>1: out+=list(x-y)
    return np.array(out)
lines=[]
for A,B in [("KAN-noBase","Linear"),("KAN-B","Linear"),("KAN-RBF","Linear"),("MLP","Linear"),("SiLU-Lin","Linear"),("KAN-noBase","MLP"),("KAN-noBase","SiLU-Lin"),("KAN-B","SiLU-Lin"),("KAN-noBase","KAN-B")]:
    c=[]
    for met in ["stsb_test_S","transfer_S"]:
        dd=diffs(r1,A,B,met,["encoder","d"]); p=wilcoxon(dd).pvalue
        c.append(f"{dd.mean():+.4f} & {int((dd>0).sum())}/{len(dd)} & {p:.1e}")
    lines.append(f"{A} vs {B} & "+" & ".join(c)+r" \\")
open(OUT+"tab_agg_r1.tex","w").write("\n".join(lines))
# ---------- strong baselines V6
lines=[]
for B in ["Linear","Linear-wd0.1","MLP","MLP-drop0.3","MatAdaptor","KAN-RBF"]:
    c=[]
    for met in ["stsb_test_S","transfer_S"]:
        dd=diffs(v6,"KAN-noBase",B,met,["encoder","d"]); p=wilcoxon(dd).pvalue
        c.append(f"{dd.mean():+.4f} & {int((dd>0).sum())}/{len(dd)} & {p:.1e}")
    lines.append(f"{B} & "+" & ".join(c)+r" \\")
open(OUT+"tab_v6_tests.tex","w").write("\n".join(lines))
H6=["Linear","Linear-wd0.1","MLP","MLP-drop0.3","MatAdaptor","KAN-RBF","KAN-noBase"]
rk=v6.groupby(["encoder","d","head"]).transfer_S.mean().groupby(level=[0,1]).rank(ascending=False).groupby(level=2).mean()
rk2=v6.groupby(["encoder","d","head"]).stsb_test_S.mean().groupby(level=[0,1]).rank(ascending=False).groupby(level=2).mean()
mean_t=v6.groupby("head").transfer_S.mean(); mean_s=v6.groupby("head").stsb_test_S.mean()
par=v6[(v6.encoder=="minilm")&(v6.d==128)].groupby("head").params.first()
open(OUT+"tab_v6_rank.tex","w").write("\n".join(f"{h} & {par[h]:,} & {f(mean_s[h])} & {rk2[h]:.1f} & {f(mean_t[h])} & {rk[h]:.1f}"+r" \\" for h in H6))
# ---------- basis (Fourier) R1 V1
b=v1[(v1.regime=="R1-gold")&(v1.seed>=0)]
lines=[]
for h in ["Linear","MLP","KAN-B","KAN-RBF","KAN-Fourier"]:
    s=b[b["head"]==h]; lines.append(f"{h} & {f(s.stsb_test_S.mean())} & {f(s.transfer_S.mean())}"+r" \\")
open(OUT+"tab_basis.tex","w").write("\n".join(lines))
# ---------- shape
sh=v3[v3["head"].str.startswith("KAN")].groupby("head")[["nl_beyond_silu_w","spline_var_share"]].agg(["mean","min","max"])
open(OUT+"shape.txt","w").write(sh.to_string())
# ---------- per-dataset gain (R1, KAN-noBase - Linear)
T=["sts12","sts13","sts14","sts15","sts16","sickr","stsb_test"]
open(OUT+"tab_perdataset.tex","w").write(" & ".join(f"{diffs(r1,'KAN-noBase','Linear',f'{k}_S',['encoder','d']).mean():+.3f}" for k in T)+r" \\")
# ---------- e2e
E=e2e.groupby(["encoder","d","head"])[["stsb_test_S","transfer_S"]].mean()
lines=[]
for enc in ["minilm","bge"]:
    for h,d in [("FT-cos",384),("Matryoshka",64),("Linear",64),("MLP",64),("SiLU-Lin",64),("KAN-B",64),("KAN-RBF",64),("KAN-noBase",64)]:
        x=E.loc[(enc,d,h)]; lines.append(f"{ENC[enc]} & {h} & {d} & {f(x.stsb_test_S)} & {f(x.transfer_S)}"+r" \\")
open(OUT+"tab_e2e.tex","w").write("\n".join(lines))
# summary numbers to stdout
print(open(OUT+"shape.txt").read()); print("perdataset:",open(OUT+"tab_perdataset.tex").read())
print("r1 pairs:",len(diffs(r1,'KAN-noBase','Linear','transfer_S',['encoder','d'])))
print(dep.to_string())
