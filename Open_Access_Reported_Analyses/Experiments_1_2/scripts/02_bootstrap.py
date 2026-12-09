"""10,000 crossed resamples for the reported full-sample rating contrasts only."""
import numpy as np
import pandas as pd
from common import *
B=10000
rng=np.random.default_rng(20261107)
ratings=pd.read_csv(DERIVED/'ratings.csv')
def bootstrap_cells(d,cell_ids,items=None,item_weights=None,ncells=8,value='rating'):
    ids=np.sort(d.participant.unique()); items=np.sort(d.item.unique()) if items is None else items
    pi=pd.Categorical(d.participant,categories=ids).codes
    ii=pd.Categorical(d.item,categories=items).codes
    pw=np.zeros((B,len(ids)),int)
    unit_list=d[['participant','list']].drop_duplicates().set_index('participant')['list']
    for li in sorted(unit_list.unique()):
        which=np.flatnonzero(unit_list.reindex(ids).to_numpy()==li);n=len(which)
        pw[:,which]=rng.multinomial(n,np.full(n,1/n),size=B)
    if item_weights is None:item_weights=rng.multinomial(len(items),np.full(len(items),1/len(items)),size=B)
    out=np.empty((B,ncells))
    y=d[value].to_numpy(float)
    for c in range(ncells):
        mask=cell_ids==c
        # batching limits peak memory even for 10,000 x 5,000 trials.
        for a in range(0,B,250):
            z=pw[a:a+250,pi[mask]]*item_weights[a:a+250,ii[mask]]
            out[a:a+250,c]=(z@y[mask])/z.sum(axis=1)
    assert np.isfinite(out).all()
    observed=np.array([y[cell_ids==c].mean() for c in range(ncells)])
    return observed,out


items=np.sort(ratings.item.unique())
iw=rng.multinomial(len(items),np.full(len(items),1/len(items)),size=B)
all_samples={}
for e in [1,2]:
 d=ratings[ratings.experiment==e]
 c=np.array([CONDITIONS.index(x)*2+int(p) for x,p in zip(d.condition,d.parenthetical)])
 obs,samples=bootstrap_cells(d,c,items,iw)
 all_samples[f'e{e}_all_items']=samples
np.savez_compressed(MODELS/'bootstrap_rating_cells.npz',**all_samples)
print('Rebuilt only the two full-sample bootstrap arrays.')
