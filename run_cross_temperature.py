import argparse, zipfile, re, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.features import make_features_one_file, get_feature_columns
from src.baselines import train_random_forest, train_xgboost, evaluate_predictions

def main():
 p=argparse.ArgumentParser(); p.add_argument('--zip',required=True); p.add_argument('--output',default='outputs'); p.add_argument('--train-rows',type=int,default=3000); p.add_argument('--test-stride',type=int,default=10); a=p.parse_args()
 out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(42); temps=[5,15,25,35,45]; train={}; test={}; inventory=[]
 with zipfile.ZipFile(a.zip) as z:
  for t in temps:
   chunks=[]; tests=[]; cols=None
   names=sorted(n for n in z.namelist() if re.search(rf'_{t}deg\.csv$',n))
   assert len(names)==12,(t,len(names))
   for n in names:
    cycle=int(Path(n).name.split('_')[0]); df=pd.read_csv(z.open(n)); inventory.append(dict(temperature=t,file=Path(n).name,rows=len(df),missing=int(df.isna().sum().sum())))
    if cycle in (9,10): continue
    f=make_features_one_file(df.sort_values('Time').reset_index(drop=True)); cols=get_feature_columns(f)
    if cycle<=8:
     f['_random']=rng.random(len(f)); chunks.append(f.nsmallest(a.train_rows,'_random'))
    else:
     f=f.iloc[::a.test_stride].copy(); f['file_name']=Path(n).name; tests.append(f)
   train[t]=pd.concat(chunks,ignore_index=True).nsmallest(a.train_rows,'_random').drop(columns='_random'); test[t]=pd.concat(tests,ignore_index=True); print('prepared',t, len(train[t]),len(test[t]),flush=True)
 pd.DataFrame(inventory).to_csv(out/'data_inventory.csv',index=False)
 rows=[]; per=[]; bins=[]; pred=[]; importance=[]
 def run(label,training,targets):
  for model,fn,params in [('RF',train_random_forest,dict(n_estimators=50,max_depth=12,min_samples_leaf=2)),('XGB',train_xgboost,dict(n_estimators=200,max_depth=4,learning_rate=.05,reg_lambda=1.0))]:
   m=fn(training[cols],training.SOC,**params)
   if label=='25':
    importance.extend(dict(model=model,feature=c,importance=float(v)) for c,v in zip(cols,m.feature_importances_))
   for t in targets:
    f=test[t]; y=f.SOC.to_numpy(); yh=np.clip(m.predict(f[cols]),0,1); met=evaluate_predictions(y,yh); rows.append(dict(training=label,test_temperature=t,model=model,n=len(y),train_n=len(training),**met)); print(label,t,model,round(met['rmse_pct'],4),flush=True)
    for file in f.file_name.unique():
     mask=f.file_name.to_numpy()==file; per.append(dict(training=label,test_temperature=t,model=model,file=file,n=int(mask.sum()),**evaluate_predictions(y[mask],yh[mask])))
    for lo in [0,.2,.4,.6,.8]:
     mask=(y>=lo)&(y<lo+.2 if lo<.8 else y<=1)
     if mask.any(): bins.append(dict(training=label,test_temperature=t,model=model,soc_low=lo,n=int(mask.sum()),**evaluate_predictions(y[mask],yh[mask])))
    if label in ('25','all'):
     pred.append(pd.DataFrame(dict(training=label,test_temperature=t,model=model,file=f.file_name,time=f.Time,reference=y,prediction=yh)))
  pd.DataFrame(rows).to_csv(out/'cross_temperature_metrics.csv',index=False)
 for t in temps: run(str(t),train[t],temps)
 run('all',pd.concat([train[t].sample(n=a.train_rows//5,random_state=42) for t in temps]),temps)
 for t in temps: run('exclude_'+str(t),pd.concat([train[u].sample(n=a.train_rows//4,random_state=42) for u in temps if u!=t]),[t])
 pd.DataFrame(per).to_csv(out/'per_file_metrics.csv',index=False); pd.DataFrame(bins).to_csv(out/'error_by_soc_range.csv',index=False); pd.DataFrame(importance).to_csv(out/'feature_importance.csv',index=False); pd.concat(pred).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
 d=pd.DataFrame(rows)
 for model in ['RF','XGB']:
  g=d[(d.model==model)&d.training.isin(list(map(str,temps)))].pivot(index='training',columns='test_temperature',values='rmse_pct').reindex(index=list(map(str,temps)),columns=temps)
  fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(g.values); fig.colorbar(im,ax=ax,label='RMSE (percentage points)'); ax.set_xticks(range(5),temps); ax.set_yticks(range(5),temps); ax.set(xlabel='Test temperature (°C)',ylabel='Training temperature (°C)',title=f'{model}: cross-temperature generalization');
  for i in range(5):
   for j in range(5): ax.text(j,i,f'{g.iloc[i,j]:.3f}',ha='center',va='center',color='white' if g.iloc[i,j] < (g.values.max()+g.values.min())/2 else 'black')
  fig.tight_layout(); fig.savefig(out/f'heatmap_{model}.png',dpi=180); plt.close(fig)
  fig,ax=plt.subplots(figsize=(7,4));
  for label in ['25','all']:
   q=d[(d.model==model)&(d.training==label)].sort_values('test_temperature'); ax.plot(q.test_temperature,q.rmse_pct,marker='o',label=label)
  q=d[(d.model==model)&d.training.str.startswith('exclude')].sort_values('test_temperature'); ax.plot(q.test_temperature,q.rmse_pct,marker='o',label='leave-one-temperature-out'); ax.set(xlabel='Test temperature (°C)',ylabel='RMSE (percentage points)',title=f'{model}: training strategies'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'strategies_{model}.png',dpi=180); plt.close(fig)
 (out/'protocol.json').write_text(json.dumps(dict(train_rows=a.train_rows,test_stride=a.test_stride,features=len(cols),seed=42,train_cycles=list(range(1,9)),test_cycles=[11,12],validation_cycles_unused=[9,10],parameters='fixed from previous 25C report'),indent=2))
if __name__=='__main__': main()
