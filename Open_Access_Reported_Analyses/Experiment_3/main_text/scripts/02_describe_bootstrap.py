"""Observed choices and crossed participant-within-list x item bootstrap.

The same resampling weights apply jointly to all four conditions. Each
replicate uses weighted cell ratios, then takes an equal-condition contrast.
"""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def summarize(x,**kw):
 return dict(kw,estimate=float(np.mean(x)),lower=float(np.quantile(x,.025)),upper=float(np.quantile(x,.975)))
def bootstrap(d,B=10000,seed=20261124):
 rng=np.random.default_rng(seed);ids=np.sort(d.participant.unique());items=np.sort(d.item.unique())
 pi=pd.Categorical(d.participant,categories=ids).codes;ii=pd.Categorical(d.item,categories=items).codes
 unitlist=d[['participant','list']].drop_duplicates().set_index('participant')['list'].reindex(ids).to_numpy()
 pw=np.zeros((B,len(ids)),int)
 for li in np.unique(unitlist):
  idx=np.flatnonzero(unitlist==li);n=len(idx);pw[:,idx]=rng.multinomial(n,np.full(n,1/n),size=B)
 iw=rng.multinomial(len(items),np.full(len(items),1/len(items)),size=B)
 levels=[x for x in ['low','high','highlow','lowhigh'] if x in set(d.condition)]
 y=d.choice.to_numpy();out=np.empty((B,len(levels)))
 for k,lev in enumerate(levels):
  mask=d.condition.eq(lev).to_numpy()
  for j in range(0,B,250):
   w=pw[j:j+250,pi[mask]]*iw[j:j+250,ii[mask]]
   out[j:j+250,k]=(w@y[mask])/w.sum(axis=1)
 assert np.isfinite(out).all()
 return levels,out
if __name__=='__main__':
 d=pd.read_csv(ROOT/'data/choices.csv');levels,samples=bootstrap(d)
 T=ROOT/'results/tables'
 counts=d.groupby(['task','condition']).choice.agg(['count','sum','mean']).reset_index();counts['other']=counts['count']-counts['sum'];counts['percent']=100*counts['mean'];counts.to_csv(T/'cell_counts.csv',index=False)
 rows=[]
 for k,lev in enumerate(levels):rows.append(dict(summarize(100*samples[:,k],quantity='p_'+lev),estimate=float(100*d.loc[d.condition.eq(lev),'choice'].mean())))
 for label,a,b in [('single_contrast','high','low'),('double_contrast','highlow','lowhigh')]:
  val=100*(samples[:,levels.index(a)]-samples[:,levels.index(b)])
  obs=100*(d.loc[d.condition.eq(a),'choice'].mean()-d.loc[d.condition.eq(b),'choice'].mean())
  rows.append(dict(summarize(val,quantity=label),estimate=float(obs)))
 pd.DataFrame(rows).to_csv(T/'bootstrap.csv',index=False)
 np.savez_compressed(ROOT/'models/bootstrap.npz',cells=samples,levels=np.array(levels),seed=20261124,replicates=10000)
 print(pd.DataFrame(rows).round(4).to_string(index=False))
