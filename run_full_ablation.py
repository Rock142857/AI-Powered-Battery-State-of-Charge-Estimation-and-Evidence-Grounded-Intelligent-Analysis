"""Staged full-feature ablation for the TU Berlin drive-cycle dataset.
Prepare each temperature independently to avoid holding all raw data in memory.
Then fit 8 models on equal-temperature samples (600 per temperature) and
measure them on both held-out cycles at all 5 temperatures.
"""
import argparse, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.features import make_features_one_file, get_feature_columns
from src.baselines import train_random_forest, train_xgboost, evaluate_predictions
TEMPS=(5,15,25,35,45)

def prepare(t, archive, cache):
    rng=np.random.default_rng(42+t)
    train=[]; test=[]
    with zipfile.ZipFile(archive) as z:
        names=sorted(n for n in z.namelist() if re.search(rf'_{t}deg\.csv$',n))
        if len(names)!=12: raise ValueError(f'Expected 12 files, found {len(names)} at {t} C')
        for name in names:
            cycle=int(Path(name).name.split('_')[0])
            if cycle in (9,10): continue
            df=pd.read_csv(z.open(name)).sort_values('Time').reset_index(drop=True)
            f=make_features_one_file(df)
            if cycle<=8:
                f['_sampling_key']=rng.random(len(f))
                train.append(f.nsmallest(600,'_sampling_key'))
            else: test.append(f.iloc[::10].copy())
    train=pd.concat(train,ignore_index=True).nsmallest(600,'_sampling_key').drop(columns='_sampling_key').reset_index(drop=True)
    test=pd.concat(test,ignore_index=True)
    assert len(get_feature_columns(train))==78
    # Trusted local cache: do not load pickle files from untrusted sources.
    train.to_pickle(cache/f'train_{t}.pkl'); test.to_pickle(cache/f'test_{t}.pkl')
    print(f'Prepared {t} C: {len(train)} training rows, {len(test)} test rows',flush=True)

def fit(cache,out):
    train=pd.concat([pd.read_pickle(cache/f'train_{t}.pkl') for t in TEMPS],ignore_index=True)
    tests={t:pd.read_pickle(cache/f'test_{t}.pkl') for t in TEMPS}
    cols=get_feature_columns(train)
    groups={'Full (78)':cols,'No cumulative Ah (76)':[c for c in cols if c not in ('cum_Ah','cum_abs_Ah')], 'No cumulative Ah or time (75)':[c for c in cols if c not in ('cum_Ah','cum_abs_Ah','Time')], 'VIT only (3)':['Voltage','Current','Temperature']}
    models=[('RF',train_random_forest,dict(n_estimators=50,max_depth=12,min_samples_leaf=2)),('XGB',train_xgboost,dict(n_estimators=200,max_depth=4,learning_rate=.05,reg_lambda=1.0))]
    rows=[]
    for group,features in groups.items():
        for model,fn,params in models:
            m=fn(train[features],train.SOC,**params)
            for t,f in tests.items():
                pred=np.clip(m.predict(f[features]),0,1)
                r=dict(group=group,model=model,test_temperature=t,n=len(f),train_n=len(train),features=len(features),**evaluate_predictions(f.SOC,pred));rows.append(r)
                print(f'{group}, {model}, {t} C: RMSE={r["rmse_pct"]:.6f} pp',flush=True)
            pd.DataFrame(rows).to_csv(out/'ablation_all_temperatures.csv',index=False)
    d=pd.DataFrame(rows)
    summary=d.groupby(['group','model','features'],sort=False).agg(mean_rmse_pp=('rmse_pct','mean'),worst_rmse_pp=('rmse_pct','max'),mean_mae_pp=('mae_pct','mean')).reset_index()
    summary.to_csv(out/'ablation_all_temperatures_summary.csv',index=False)
    for model,_,_ in models:
        fig,ax=plt.subplots(figsize=(8.6,4.9));
        for group in groups:
            g=d[(d.model==model)&(d.group==group)]
            ax.plot(g.test_temperature,g.rmse_pct,marker='o',label=group)
        ax.set(xlabel='Test temperature (°C)',ylabel='RMSE (SOC percentage points)',title=f'{model}: full feature ablation, pooled training');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'ablation_all_{model}.png',dpi=190);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.2,4.8));x=np.arange(4);w=.34
    for i,(model,_,_) in enumerate(models):
        s=summary[summary.model==model].set_index('group').loc[list(groups)]
        bars=ax.bar(x+(i-.5)*w,s.mean_rmse_pp,w,label=model);ax.bar_label(bars,fmt='%.3f',fontsize=9)
    ax.set_xticks(x,['78: Full','76: No Ah','75: No Ah/time','3: VIT']);ax.set_ylabel('Mean RMSE across temperatures (pp)');ax.set_title('Full-feature ablation | pooled training');ax.legend();ax.grid(axis='y',alpha=.2);ax.set_ylim(0,max(summary.mean_rmse_pp)*1.18);fig.tight_layout();fig.savefig(out/'ablation_all_summary.png',dpi=190);plt.close(fig)
    (out/'full_ablation_protocol.json').write_text(json.dumps(dict(temperatures=TEMPS,training_cycles=list(range(1,9)),test_cycles=[11,12],validation_cycles_unused=[9,10],train_rows_per_temperature=600,test_stride=10,sampling_seed='42 + nominal temperature',feature_groups={k:v for k,v in groups.items()},parameters='fixed from prior 25 C tuning',aggregate='unweighted mean of five temperature-level RMSE values'),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',default='../2_preprocessed.zip');p.add_argument('--cache',default='ablation_cache');p.add_argument('--output',default='outputs');p.add_argument('--prepare-temperature',type=int,choices=TEMPS);p.add_argument('--fit',action='store_true');a=p.parse_args();cache=Path(a.cache);cache.mkdir(exist_ok=True,parents=True);out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    if a.prepare_temperature is not None: prepare(a.prepare_temperature,a.zip,cache)
    if a.fit: fit(cache,out)
    if a.prepare_temperature is None and not a.fit: p.error('Choose --prepare-temperature or --fit')
if __name__=='__main__':main()
