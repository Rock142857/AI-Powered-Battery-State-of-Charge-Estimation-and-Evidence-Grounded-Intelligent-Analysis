"""A smaller, independently runnable 25 C ablation; no history-window features."""
import argparse,zipfile,re
from pathlib import Path
import numpy as np,pandas as pd
from src.baselines import train_random_forest,train_xgboost,evaluate_predictions

def main():
 p=argparse.ArgumentParser();p.add_argument('--zip',required=True);p.add_argument('--output',default='outputs');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 tr=[];te=[];rng=np.random.default_rng(42)
 with zipfile.ZipFile(a.zip) as z:
  for name in sorted(n for n in z.namelist() if re.search(r'_25deg\.csv$',n)):
   cycle=int(Path(name).name.split('_')[0]);
   if cycle in (9,10):continue
   f=pd.read_csv(z.open(name),usecols=['Time','Voltage','Current','Temperature','SOC']).sort_values('Time');dt=f.Time.diff().fillna(0).clip(lower=0);f['cum_Ah']=(f.Current*dt).cumsum()/3600;f['cum_abs_Ah']=(f.Current.abs()*dt).cumsum()/3600;f=f.iloc[99:].dropna();
   if cycle<=8:
    f['_random']=rng.random(len(f));tr.append(f.nsmallest(3000,'_random'))
   else:te.append(f.iloc[::10])
 train=pd.concat(tr).nsmallest(3000,'_random');test=pd.concat(te);rows=[]
 for group,cols in [('VIT_Time_Ah',['Voltage','Current','Temperature','Time','cum_Ah','cum_abs_Ah']),('VIT_Time',['Voltage','Current','Temperature','Time']),('VIT',['Voltage','Current','Temperature'])]:
  for model,fn,params in [('RF',train_random_forest,dict(n_estimators=50,max_depth=12,min_samples_leaf=2)),('XGB',train_xgboost,dict(n_estimators=200,max_depth=4,learning_rate=.05,reg_lambda=1.0))]:
   m=fn(train[cols],train.SOC,**params);pred=np.clip(m.predict(test[cols]),0,1);r=dict(model=model,group=group,features=len(cols),train_n=len(train),test_n=len(test),**evaluate_predictions(test.SOC,pred));rows.append(r);print(r,flush=True)
 pd.DataFrame(rows).to_csv(out/'lightweight_ablation_metrics.csv',index=False)
if __name__=='__main__':main()
