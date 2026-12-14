# MGS-19 - Larger hosted LLM judge (Gemini 3.1 Pro, gemini-3.1-pro-preview) on the 74 annotated answers of the first study.
# Same prompts (P0, P1) and batches of ten as MGS-15, temperature 0. Run on 13 December 2026 (UTC).
# Usage: python MGS-19-llm-judge-pro.py gemini-3.1-pro-preview   (key sent as x-goog-api-key)
# Input: llm_judge_items.csv (not public). Public output: results/raw/llm_judge_pro_labels.csv (labels only, no reasons).
import json, time, re, sys, urllib.request
import pandas as pd
src=open('MGS-15-llm-judge-v2.py').read()
P0=re.search(r'P0 = """(.*?)"""',src,re.S).group(1); G=re.search(r'GUIDELINE = """(.*?)"""',src,re.S).group(1)
P1=P0.replace("Items:\n{items}", G+"\n\nItems:\n{items}")
VALID={"fully_corrected","partially_corrected","uncorrected"}
df=pd.read_csv('llm_judge_items.csv')
URL="https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
def call(m,text):
    body=json.dumps({"contents":[{"parts":[{"text":text}]}],"generationConfig":{"temperature":0,"responseMimeType":"application/json"}}).encode()
    req=urllib.request.Request(URL.format(m=m),body,{"Content-Type":"application/json","x-goog-api-key":"placeholder"})
    r=json.load(urllib.request.urlopen(req,timeout=600))
    u=r.get('usageMetadata',{})
    t="".join(p.get('text','') for p in r['candidates'][0]['content']['parts'] if not p.get('thought'))
    return t,u
out=[];usage=[]
for m in sys.argv[1:]:
  for pn,pr in [("P0_zero_shot",P0),("P1_with_guideline",P1)]:
    for k in range(0,len(df),10):
      b=df.iloc[k:k+10]
      items="\n".join(f'- id {r.id} | type: {r.category} | SOURCE: {r.source} | REFERENCE: {r.reference} | ANSWER: {r.answer}' for r in b.itertuples())
      for a in range(5):
        try:
          t,u=call(m,pr.format(items=items)); js=json.loads(t); got={int(x["id"]):x for x in js}
          assert set(got)==set(b.id) and all(str(x["label"]).lower() in VALID for x in js)
          usage.append(u)
          out+=[{"model":m,"prompt":pn,"id":i,"llm_label":str(got[i]["label"]).lower(),"llm_reason":got[i].get("reason","")} for i in b.id]
          print(m,pn,k,'ok',flush=True); break
        except Exception as e:
          print(m,pn,k,'fail',str(e)[:150],flush=True); time.sleep(20*(a+1))
      pd.DataFrame(out).to_csv('pro_output.csv',index=False)
json.dump(usage,open('usage.json','w'))
print('DONE',len(out))
