"""Reproducible course extensions. Prepare caches with run_full_ablation.py first."""
import json,zipfile,re
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from src.features import make_features_one_file,get_feature_columns
from src.baselines import train_random_forest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=[5,15,25,35,45]; O=Path('outputs'); C=Path('ablation_cache')
train=pd.concat([pd.read_pickle(C/f'train_{t}.pkl') for t in T],ignore_index=True)
tests=pd.concat([pd.read_pickle(C/f'test_{t}.pkl').assign(nominal_temperature=t) for t in T],ignore_index=True)
cols=get_feature_columns(train); model=train_random_forest(train[cols],train.SOC,n_estimators=50,max_depth=12,min_samples_leaf=2)
features=['Voltage','Current','Temperature','Power']; scaler=StandardScaler().fit(train[features]); X=scaler.transform(train[features]); Y=scaler.transform(tests[features]); scores=[]
for k in range(2,7):
 m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(X); scores.append(dict(k=k,silhouette=silhouette_score(X,m.labels_),inertia=m.inertia_))
s=pd.DataFrame(scores); s.to_csv(O/'kmeans_selection.csv',index=False); k=int(s.loc[s.silhouette.idxmax(),'k']); km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(X); tests['cluster']=km.predict(Y); tests['prediction']=np.clip(model.predict(tests[cols]),0,1); tests['error_pp']=100*(tests.prediction-tests.SOC)
cluster=tests.groupby('cluster').agg(n=('SOC','size'),voltage_V=('Voltage','mean'),current_A=('Current','mean'),temperature_C=('Temperature','mean'),power_W=('Power','mean'),rmse_pp=('error_pp',lambda x:np.sqrt(np.mean(x*x)))).reset_index();cluster.to_csv(O/'kmeans_cluster_metrics.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4));ax.bar(cluster.cluster.astype(str),cluster.rmse_pp);ax.set(xlabel='Cluster ID',ylabel='RMSE (pp)',title=f'Held-out SOC errors by operating cluster (k={k})');fig.tight_layout();fig.savefig(O/'kmeans_cluster_metrics.png',dpi=180);plt.close(fig)
print('KMEANS',s.to_string(index=False),cluster.to_string(index=False),flush=True)
# Split conformal calibration: only the 25 C validation cycles, no test labels used for calibration.
cal=[]
with zipfile.ZipFile('../2_preprocessed.zip') as z:
 for name in z.namelist():
  if re.search(r'/(9_US06|10_PDTCB)_25deg\.csv$',name):
   f=make_features_one_file(pd.read_csv(z.open(name)).sort_values('Time').reset_index(drop=True)).iloc[::10];cal.append(f)
cal=pd.concat(cal,ignore_index=True); residual=np.abs(cal.SOC.to_numpy()-np.clip(model.predict(cal[cols]),0,1)); alpha=.1; rank=min(len(residual),int(np.ceil((len(residual)+1)*(1-alpha))));q=float(np.partition(residual,rank-1)[rank-1]); rows=[]
for t,g in tests.groupby('nominal_temperature'):
 lo=np.maximum(0,g.prediction-q);hi=np.minimum(1,g.prediction+q);rows.append(dict(temperature_C=t,n=len(g),coverage=float(((g.SOC>=lo)&(g.SOC<=hi)).mean()),mean_width_pp=float((hi-lo).mean()*100),calibration_n=len(cal),radius_pp=q*100))
u=pd.DataFrame(rows);u.to_csv(O/'conformal_coverage.csv',index=False);fig,ax=plt.subplots(figsize=(8,4));ax.bar(u.temperature_C.astype(str),u.coverage*100);ax.axhline(90,ls='--',label='Nominal 90%');ax.set(xlabel='Test temperature (°C)',ylabel='Empirical coverage (%)',ylim=(0,105),title='Split-conformal SOC intervals | calibration at 25°C');ax.legend();fig.tight_layout();fig.savefig(O/'conformal_coverage.png',dpi=180);plt.close(fig); print('CONFORMAL',u.to_string(index=False),flush=True)
