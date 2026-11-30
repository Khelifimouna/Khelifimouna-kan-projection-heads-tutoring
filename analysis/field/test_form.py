import sys, types, importlib.util, pandas as pd, numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix
t=types.ModuleType("torch"); t.set_num_threads=lambda n:None; t.no_grad=lambda: (lambda f:f)
nnm=types.ModuleType("torch.nn"); nnm.Module=object; fm=types.ModuleType("torch.nn.functional"); t.nn=nnm; nnm.functional=fm
sys.modules.update({"torch":t,"torch.nn":nnm,"torch.nn.functional":fm})
spec=importlib.util.spec_from_file_location("ev","/home/user/app_v2/evaluator_v2.py"); ev=importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
A=pd.read_csv("annotations_merged.csv")
ST=pd.read_csv("../../data/field/sessions_matched.csv")
D=A.merge(ST,on=["user_id","session_idx"]); D["source"]=D.instruction_fr.str.extract(r'"([^"]+)"')[0]
fa=ev.FormAgent(); m={"uncorrected":0,"partially_corrected":1,"fully_corrected":2}
res=[fa.evaluate(l,r,s) for l,r,s in zip(D.learner_sentence,D.reference_sentence,D.source)]
D["lab"]=[x.label for x in res]; D["xai"]=[x.xai_explanation for x in res]
print("labels FormAgent:",D.lab.value_counts().to_dict())
C=D[D.agree & D.lab.isin(m)].copy(); C["p"]=C.lab.map(m); C["y"]=C.cons.round().astype(int)
for name,T in [("TEST",C[(C.group=="aug_nov")&~C.user_id.isin({"U22","U30","U31"})]),("DEV",C[C.group=="dev57"]),("TOUS",C)]:
    print(f"{name:5s} n={len(T)} accord={np.mean(T.p==T.y):.3f} kappa={cohen_kappa_score(T.p,T.y):.3f}")
print(confusion_matrix(C.y,C.p,labels=[0,1,2]))
# fragments réels (non annotés) : détection
frag=ST[ST.match_status=="ambiguous"].learner_sentence.tolist()
print("\nExemples d'explications :")
for i in [0,5,13,15,21,62]: print(" -",D.learner_sentence[i],"=>",D.lab[i],"|",D.xai[i])
