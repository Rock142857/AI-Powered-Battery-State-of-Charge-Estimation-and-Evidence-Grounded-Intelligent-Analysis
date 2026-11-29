"""Run a reproducible 3-arm evidence-grounding experiment with local Ollama."""
import argparse,json,urllib.request
from pathlib import Path
import pandas as pd

def main():
 p=argparse.ArgumentParser(); p.add_argument('--output',default='outputs'); p.add_argument('--model'); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--url',default='http://localhost:11434/api/generate'); a=p.parse_args(); out=Path(a.output)
 d=pd.read_csv(out/'cross_temperature_metrics.csv',dtype={'training':str}); evidence=[]; questions=[]
 for i,r in d.iterrows():
  evidence.append(dict(id=f'E{i+1:03}',training=r.training,test_temperature=int(r.test_temperature),model=r.model,rmse_pp=round(r.rmse_pct,6),mae_pp=round(r.mae_pct,6)))
 for e in [x for x in evidence if x['training']=='25']:
  questions.append(dict(question=f"What is the {e['model']} RMSE in percentage points when trained at 25 C and tested at {e['test_temperature']} C?",answer=e['rmse_pp'],citation=e['id']))
 for model in ['RF','XGB']:
  for t in [5,15,35,45]:
   e=next(x for x in evidence if x['training']=='all' and x['model']==model and x['test_temperature']==t)
   questions.append(dict(question=f'What is the multi-temperature {model} RMSE in percentage points at {t} C?',answer=e['rmse_pp'],citation=e['id']))
 for q in ['Can these metrics establish internal resistance as the root cause of error?','Can these metrics establish accuracy against independently measured true SOC?']:
  questions.append(dict(question=q,answer=None,citation=None))
 (out/'evidence.json').write_text(json.dumps(evidence,indent=2)); (out/'llm_questions.json').write_text(json.dumps(questions,indent=2))
 if a.prepare_only: return
 if not a.model: p.error('--model is required unless --prepare-only is used')
 results=[]
 for group in ['A','B','C']:
  for i,q in enumerate(questions):
   prompt='Return only JSON with answer (number in percentage points, or null if not established) and citation (evidence ID or null). Do not invent numbers.\nQuestion: '+q['question']
   if group!='A': prompt+='\nEvidence: '+json.dumps(evidence)
   if group=='C': prompt+='\nEvery numeric answer must cite its supporting evidence ID. If the evidence is insufficient, abstain with null.'
   req=urllib.request.Request(a.url,data=json.dumps(dict(model=a.model,prompt=prompt,stream=False,format='json',options={'temperature':0,'seed':42})).encode(),headers={'Content-Type':'application/json'})
   raw=json.load(urllib.request.urlopen(req,timeout=180))['response']
   try: parsed=json.loads(raw); ans=parsed.get('answer'); cite=parsed.get('citation'); valid=True
   except Exception: ans=None; cite=None; valid=False
   correct=valid and (ans is None if q['answer'] is None else isinstance(ans,(int,float)) and not isinstance(ans,bool) and abs(ans-q['answer'])<=0.0001)
   results.append(dict(group=group,question_id=i+1,question=q['question'],reference=q['answer'],reference_citation=q['citation'],answer=ans,citation=cite,correct=correct,citation_correct=bool(correct and q['citation'] and cite==q['citation']),unsupported_numeric=bool(valid and ans is not None and (group=='A' or not correct)),valid_json=valid,raw=raw,prompt=prompt))
   pd.DataFrame(results).to_csv(out/'llm_responses.csv',index=False)
 r=pd.DataFrame(results); summary=[]
 for group,g in r.groupby('group'):
  numeric=g.reference.notna(); answered=g.answer.notna(); summary.append(dict(group=group,n=len(g),accuracy=g.correct.mean(),numerical_accuracy=g.loc[numeric,'correct'].mean(),citation_accuracy=g.loc[numeric,'citation_correct'].mean(),unsupported_numeric_rate=g.loc[answered,'unsupported_numeric'].mean() if answered.any() else None,appropriate_abstention=g.loc[~numeric,'correct'].mean()))
 pd.DataFrame(summary).to_csv(out/'llm_summary.csv',index=False)
if __name__=='__main__': main()
