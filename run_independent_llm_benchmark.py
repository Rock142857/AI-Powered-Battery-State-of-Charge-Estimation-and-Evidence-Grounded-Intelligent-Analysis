"""Independent 60-request evidence-grounding benchmark.
Ollama requests are stateless: no chat history, no reference-answer fields.
The same model, temperature, output schema and question are used in each arm.
No response or score is fabricated if the endpoint is unavailable.
"""
import argparse, csv, hashlib, json, random, re, time, urllib.request
from pathlib import Path
import pandas as pd

SCHEMA='Return one JSON object with keys "answer" (number in SOC percentage points, or null), "citation" (evidence ID or null), and "reason" (short string). Do not invent an answer. Use null if the answer cannot be established.'
ARMS={'A':'Question only; no experimental evidence supplied.','B':'Structured experimental evidence supplied; citations optional.','C':'Same evidence supplied; a numeric answer must cite its matching evidence ID. Abstain if the evidence does not establish the answer.'}

def prepare(out):
    evidence=json.loads((out/'evidence.json').read_text()); questions=json.loads((out/'llm_questions.json').read_text())
    assert len(evidence)==70 and len(questions)==20
    assert sum(q['answer'] is not None for q in questions)==18
    # References are stored separately and never included as separate answer fields in the prompts.
    evidence_text=json.dumps(evidence,separators=(',',':'))
    trials=[]
    for group in ARMS:
        for i,q in enumerate(questions,1):
            prompt=SCHEMA+'\n'+ARMS[group]+'\nQuestion: '+q['question']
            if group!='A': prompt+='\nExperimental evidence (JSON records): '+evidence_text
            trials.append(dict(trial_id=f'{group}-{i:02}',group=group,question_id=i,prompt=prompt,seed=42,temperature=0))
    random.Random(42).shuffle(trials)
    (out/'llm_trials_manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in trials))
    (out/'llm_benchmark_reference.json').write_text(json.dumps([dict(question_id=i,**q) for i,q in enumerate(questions,1)],indent=2))
    assert len(trials)==60 and len({t['trial_id'] for t in trials})==60
    return trials,questions

def score(trial,question,raw):
    try:
        p=json.loads(raw)
        valid=isinstance(p,dict) and 'answer' in p and 'citation' in p and 'reason' in p and isinstance(p.get('reason'),str)
        ans=p.get('answer'); cite=p.get('citation')
        if ans is not None and (not isinstance(ans,(int,float)) or isinstance(ans,bool)):valid=False
        if cite is not None and not isinstance(cite,str):valid=False
    except (ValueError,AttributeError,TypeError): valid=False;ans=None;cite=None
    ref=question['answer']; numeric=ref is not None
    correct=bool(valid and ((ans is None) if not numeric else (ans is not None and abs(ans-ref)<=.0001)))
    cite_correct=bool(valid and numeric and correct and cite==question['citation'] and trial['group']!='A')
    numeric_response=bool(valid and ans is not None)
    unsupported=bool(numeric_response and (trial['group']=='A' or not correct))
    return dict(trial_id=trial['trial_id'],group=trial['group'],question_id=trial['question_id'],reference=ref,reference_citation=question['citation'],answer=ans,citation=cite,valid_json=valid,correct=correct,citation_correct=cite_correct,numeric_response=numeric_response,unsupported_numeric=unsupported,raw=raw)

def write_status(out,model,status,completed,detail):
    s=dict(status=status,model=model,planned_independent_requests=60,completed_independent_requests=completed,detail=detail)
    (out/'llm_independent_status.json').write_text(json.dumps(s,indent=2)); print(json.dumps(s),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs');p.add_argument('--model',default='qwen2.5:7b');p.add_argument('--url',default='http://127.0.0.1:11434/api/generate');p.add_argument('--prepare-only',action='store_true');a=p.parse_args();out=Path(a.output)
    trials,questions=prepare(out)
    if a.prepare_only:
        write_status(out,a.model,'prepared_not_executed',0,'60 isolated prompts prepared; no model inference requested.');return
    results=[]
    for trial in trials:
        payload=dict(model=a.model,prompt=trial['prompt'],stream=False,format='json',options={'temperature':0,'seed':42,'num_predict':256,'num_ctx':8192})
        req=urllib.request.Request(a.url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:
            started=time.monotonic()
            with urllib.request.urlopen(req,timeout=180) as response: reply=json.load(response)
            raw=reply['response']; elapsed=time.monotonic()-started
        except Exception as e:
            write_status(out,a.model,'blocked_or_interrupted',len(results),f'{type(e).__name__}: {e}');return
        record=score(trial,questions[trial['question_id']-1],raw);record['model']=a.model;record['elapsed_s']=elapsed;record['prompt_sha256']=hashlib.sha256(trial['prompt'].encode()).hexdigest();record['endpoint_response_json']=json.dumps(reply)
        results.append(record)
        pd.DataFrame(results).to_csv(out/'llm_independent_responses.csv',index=False)
        print(f'{trial["trial_id"]}: completed ({len(results)}/60)',flush=True)
    d=pd.DataFrame(results); rows=[]
    for group,g in d.groupby('group'):
        numeric=g.reference.notna(); nr=g.numeric_response
        rows.append(dict(group=group,completed=len(g),answer_accuracy=g.correct.mean(),numeric_accuracy=g.loc[numeric,'correct'].mean(),citation_accuracy=g.loc[numeric,'citation_correct'].mean(),unsupported_numeric_rate=g.loc[nr,'unsupported_numeric'].mean() if nr.any() else None,abstention_accuracy=g.loc[~numeric,'correct'].mean(),valid_json_rate=g.valid_json.mean()))
    pd.DataFrame(rows).to_csv(out/'llm_independent_summary.csv',index=False)
    write_status(out,a.model,'completed',len(results),'All 60 requests completed. Review raw responses before interpreting scores.')
if __name__=='__main__': main()
