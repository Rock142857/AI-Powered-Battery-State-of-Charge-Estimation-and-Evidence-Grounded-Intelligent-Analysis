import argparse,zipfile,re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.features import make_features_one_file,get_feature_columns
from src.baselines import train_random_forest,train_xgboost,evaluate_predictions

def main():
 p=argparse.ArgumentParser();p.add_argument('--zip',required=True);p.add_argument('--output',default='outputs');a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
 rng=np.random.default_rng(42); trains=[];tests={}
 with zipfile.ZipFile(a.zip) as z:
  for t in [5,15,25,35,45]:
   chunks=[]; held=[]
   for n in sorted(x for x in z.namelist() if re.search(rf'_{t}deg\.csv$',x)):
    cycle=int(Path(n).name.split('_')[0]);
    if cycle in (9,10):continue
    f=make_features_one_file(pd.read_csv(z.open(n)).sort_values('Time').reset_index(drop=True))
    if cycle<=8:
     f['_random']=rng.random(len(f));chunks.append(f.nsmallest(3000,'_random'))
    else:held.append(f.iloc[::10].copy())
   trains.append(pd.concat(chunks).nsmallest(3000,'_random').drop(columns='_random').sample(n=600,random_state=42));tests[t]=pd.concat(held);print('prepared',t,flush=True)
 train=pd.concat(trains);cols=get_feature_columns(train); groups={'full':cols,'no_cumulative':[c for c in cols if c not in ['cum_Ah','cum_abs_Ah']],'no_cumulative_time':[c for c in cols if c not in ['cum_Ah','cum_abs_Ah','Time']],'VIT':['Voltage','Current','Temperature']}; rows=[]
 for name,features in groups.items():
  for model,fn,params in [('RF',train_random_forest,dict(n_estimators=50,max_depth=12,min_samples_leaf=2)),('XGB',train_xgboost,dict(n_estimators=200,max_depth=4,learning_rate=.05,reg_lambda=1.0))]:
   m=fn(train[features],train.SOC,**params)
   for t,f in tests.items():
    y=np.clip(m.predict(f[features]),0,1);r=dict(group=name,model=model,test_temperature=t,n=len(f),features=len(features),**evaluate_predictions(f.SOC,y));rows.append(r);print(name,model,t,r['rmse_pct'],flush=True)
   pd.DataFrame(rows).to_csv(out/'ablation_metrics.csv',index=False)
 d=pd.DataFrame(rows)
 for model in ['RF','XGB']:
  fig,ax=plt.subplots(figsize=(8,4.5))
  for group in groups:
   g=d[(d.model==model)&(d.group==group)];ax.plot(g.test_temperature,g.rmse_pct,marker='o',label=group)
  ax.set(xlabel='Test temperature (°C)',ylabel='RMSE (percentage points)',title=f'{model}: feature ablation');ax.legend();fig.tight_layout();fig.savefig(out/f'ablation_{model}.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
