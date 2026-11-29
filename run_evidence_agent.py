"""Deterministic tool-using evidence agent prototype; no LLM inference is claimed."""
import json
from pathlib import Path
import pandas as pd
O=Path('outputs'); trace=[]
registry={'transfer':'cross_temperature_metrics.csv','clusters':'kmeans_cluster_metrics.csv','coverage':'conformal_coverage.csv','ablation':'ablation_all_temperatures_summary.csv'}
def read(tool):
 p=O/registry[tool]; d=pd.read_csv(p); trace.append({'tool':'read_csv','source':str(p),'rows':len(d)});return d

def run(q):
 trace.clear(); kind=q['intent']; answer=None; evidence=[]
 if kind=='cluster_max':
  d=read('clusters'); r=d.loc[d.rmse_pp.idxmax()];answer={'cluster':int(r.cluster),'rmse_pp':float(r.rmse_pp)};evidence=['kmeans_cluster_metrics.csv:cluster='+str(int(r.cluster))]
 elif kind=='coverage_min':
  d=read('coverage'); r=d.loc[d.coverage.idxmin()];answer={'temperature_C':int(r.temperature_C),'coverage':float(r.coverage)};evidence=['conformal_coverage.csv:temperature_C='+str(int(r.temperature_C))]
 elif kind=='transfer_gain':
  d=read('transfer');print('training values',d.training.unique()); a=d[(d.model=='RF')&(d.training.astype(str)=='25')]; b=d[(d.model=='RF')&(d.training.astype(str)=='all')];
  if b.empty: b=d[(d.model=='RF')&(d.training.astype(str).str.lower().isin(['multi','pooled','all_temperatures']))]
  assert len(a)==len(b)==5;answer={'reduction_pct':float(100*(1-b.rmse_pct.mean()/a.rmse_pct.mean()))};evidence=['cross_temperature_metrics.csv:RF,25 vs '+str(b.training.iloc[0])]
 elif kind=='ablation_ratio':
  d=read('ablation'); d=d[d.model=='RF'].set_index('features');answer={'ratio':float(d.loc[76,'mean_rmse_pp']/d.loc[78,'mean_rmse_pp'])};evidence=['ablation_all_temperatures_summary.csv:RF,76 vs 78']
 else: answer={'status':'insufficient_evidence','reason':'No measured causal or independent ground-truth evidence in the registered artifacts.'}
 trace.append({'tool':'compute_or_abstain','intent':kind,'result':answer}); return {'question':q['question'],'intent':kind,'answer':answer,'evidence':evidence,'trace':list(trace)}
queries=[{'intent':'cluster_max','question':'Which operating cluster has the highest RF RMSE?'},{'intent':'coverage_min','question':'Which test temperature has the lowest empirical coverage?'},{'intent':'transfer_gain','question':'How much does pooled training reduce mean RF RMSE?'},{'intent':'ablation_ratio','question':'How many times larger is RF RMSE without cumulative Ah?'},{'intent':'causal','question':'Can we prove internal resistance causes the error?'},{'intent':'ground_truth','question':'Does this prove accuracy against independently measured true SOC?'}]
results=[run(q) for q in queries];(O/'agent_execution_trace.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
