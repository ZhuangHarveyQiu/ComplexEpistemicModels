"""Reconstruct the reported pair contrasts and original brms comparison.

These archives are imported November analyses; this script is not a new fit.
Pair native effects integrate participant/item/participant-by-pair variation.
"""
from pathlib import Path
from itertools import combinations
import sys,json
import numpy as np
import pandas as pd
import arviz as az
from scipy.special import expit
from scipy.stats import gaussian_kde,norm
from numpy.polynomial.hermite import hermgauss
from model_tools import stack,summary
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'results/tables'
nodes,weights=hermgauss(40);weights/=np.sqrt(np.pi)
pairrows=[];diffrows=[];cellrows=[]
for name in ['e3_choice','e3_choice_wide']:
 idata=az.from_netcdf(ROOT/f'models/{name}.nc');pairs=list(idata.posterior.pair.values)
 beta=stack(idata,'pair_order');alpha=stack(idata,'alpha');sp=stack(idata,'sd_participant');si=stack(idata,'sd_item');spp=stack(idata,'sd_participant_pair');bl=stack(idata,'list_effect')
 probs=[]
 for o in [-.5,.5]:
  variance=sp[:,0]**2+si[:,0]**2+spp**2+o**2*(sp[:,1]**2+si[:,1]**2)
  perlist=[]
  for li in range(4):
   mu=alpha+o*beta+(0 if li==0 else bl[:,li-1,None])
   pp=np.empty_like(mu)
   for k in range(len(pairs)):pp[:,k]=expit(mu[:,k,None]+np.sqrt(2*variance[:,None])*nodes)@weights
   perlist.append(pp)
  probs.append(np.mean(perlist,axis=0))
 effects=100*(probs[0]-probs[1])
 for k,pair in enumerate(pairs):
  pairrows.append(summary(effects[:,k],model=name,pair=pair))
  for j,cond in enumerate(['highlow','lowhigh']):cellrows.append(summary(100*probs[j][:,k],model=name,pair=pair,condition=cond))
 for j,k in combinations(range(len(pairs)),2):diffrows.append(summary(effects[:,j]-effects[:,k],model=name,pair_A=pairs[j],pair_B=pairs[k]))
 np.savez_compressed(ROOT/f'models/{name}_native_contrasts.npz',effects=effects,pairs=np.array(pairs,dtype=str))
 idata.close()
pd.DataFrame(pairrows).to_csv(T/'pair_order_effects.csv',index=False)
pd.DataFrame(diffrows).to_csv(T/'pair_differences.csv',index=False)

d=pd.read_csv(ROOT/'data/choices.csv');nested=d[d.task.eq('double')]
cells=nested.groupby(['pair','condition']).choice.agg(['count','sum','mean']).reset_index();cells['percent']=100*cells['mean'];cells.to_csv(T/'pair_observed_cells.csv',index=False)
obs=cells.pivot(index='pair',columns='condition',values='percent');obs['contrast']=obs.highlow-obs.lowhigh;obs.reset_index().to_csv(T/'pair_observed_contrasts.csv',index=False)
# Independent crossed bootstrap within each lexical inventory; pointwise intervals.
from bootstrap_tools import bootstrap
out=[]
for j,pair in enumerate(sorted(nested.pair.unique())):
 z=nested[nested.pair.eq(pair)];lev,bs=bootstrap(z,seed=20261124+j)
 out.append(dict(summary(100*(bs[:,lev.index('highlow')]-bs[:,lev.index('lowhigh')]),pair=pair),estimate=float(obs.loc[pair,'contrast'])))
pd.DataFrame(out).to_csv(T/'pair_bootstrap.csv',index=False)
# Original brms contrasts reoriented to match main-table positive direction.
rows=[]
for task,coef in [('single','conditionlow'),('double','conditionlowhigh')]:
 a=pd.read_csv(ROOT/f'data/original_brms_{task}.csv',index_col=0).loc[coef]
 rows.append(dict(task=task,estimate=-a['Estimate'],lower=-a['u-95% CI'],upper=-a['l-95% CI'],rhat=a.Rhat,bulk_ESS=a.Bulk_ESS,tail_ESS=a.Tail_ESS))
pd.DataFrame(rows).to_csv(T/'original_brms_contrasts.csv',index=False)
print('Rebuilt 12 pair effects, 30 pair differences, original comparisons.')
