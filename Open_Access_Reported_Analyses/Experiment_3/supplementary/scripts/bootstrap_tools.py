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
