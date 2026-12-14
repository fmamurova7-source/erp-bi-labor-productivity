import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
t=pd.read_csv('test_predictions.csv'); R=json.load(open('results.json'))
y=t.actual_productivity.values; tg=t.targeted_productivity.values
rng=np.random.default_rng(7); days=t.date.values; ud=np.unique(days); idx={u:np.where(days==u)[0] for u in ud}
def rm(a,p): return np.sqrt(np.mean((a-p)**2))
gb=t.pred_gbm.values; rf=t.pred_rf.values; pe=t.pred_pers.values; g=t.gap_true.values.astype(int)
dr=[];da=[];dm=[]
for _ in range(2000):
    ii=np.concatenate([idx[u] for u in rng.choice(ud,len(ud),replace=True)])
    dr.append(rm(y[ii],rf[ii])-rm(y[ii],tg[ii]))
    if g[ii].min()!=g[ii].max(): da.append(roc_auc_score(g[ii],tg[ii]-gb[ii])-roc_auc_score(g[ii],tg[ii]-pe[ii]))
ci=lambda v:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
print("RMSE diff RF-target CI",ci(dr),"AUC diff GBM-pers CI",ci(da))
# precision/recall at equal alert volume (top-k by score), k = persistence alerts
k=R['alerts']['Persistence rule']['alerts']
def topk(score):
    o=np.argsort(-score)[:k]; return float(g[o].mean()), float(g[o].sum()/g.sum())
print("k",k,"GBM",topk(tg-gb),"RF",topk(tg-rf),"pers",topk(tg-pe))
# alert on persistence with ties: use actual rule
print("pers rule", R['alerts']['Persistence rule'])
R['stats2']=dict(ci_rmse_rf_vs_target=ci(dr),ci_auc_gbm_vs_pers=ci(da),topk=dict(k=int(k),gbm=topk(tg-gb),rf=topk(tg-rf),pers=topk(tg-pe)))
# daily plant-level
dd=t.groupby('date').apply(lambda x: pd.Series(dict(actual=np.average(x.actual_productivity,weights=x.no_of_workers),target=np.average(x.targeted_productivity,weights=x.no_of_workers),pred=np.average(x.pred_rf,weights=x.no_of_workers),n_gap=int(x.gap_true.sum()),n=len(x))))
dd['pae']=(dd.pred-dd.actual).abs()
print(dd.round(3).to_string()); print("daily plant MAE rf",dd.pae.mean(),"target",(dd.target-dd.actual).abs().mean())
R['stats2']['daily_mae_rf']=float(dd.pae.mean()); R['stats2']['daily_mae_target']=float((dd.target-dd.actual).abs().mean())
dd.to_csv('daily.csv'); json.dump(R,open('results.json','w'),indent=1,default=float)
