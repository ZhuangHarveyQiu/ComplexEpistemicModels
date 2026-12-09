"""Crossed Bernoulli model, posterior contrasts and conditional predictive checks.

No original data are changed. All 95% parameter intervals are equal-tailed.
The internal nested coefficient is LH minus HL; reported contrasts reverse it.
"""
import os
from pathlib import Path
import tempfile
CACHE=Path(tempfile.gettempdir())/'e3_nov24_cache'; CACHE.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'mpl'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(CACHE/'numba'))
os.environ.setdefault('PYTENSOR_FLAGS',f'base_compiledir={CACHE}/pytensor')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, time, hashlib
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy.special import expit
from numpy.polynomial.hermite import hermgauss

def summary(a,**labels):
 a=np.asarray(a)
 return dict(labels,estimate=float(a.mean()),lower=float(np.quantile(a,.025)),upper=float(np.quantile(a,.975)),sd=float(a.std(ddof=1)))

def stack(idata,v):
 return idata.posterior[v].stack(sample=('chain','draw')).transpose('sample',...).values

def fit(d,name,root,force=False,draws=2000,tune=2000):
 root=Path(root); modeldir=root/'models'; tables=root/'results/tables'
 modeldir.mkdir(exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
 path=modeldir/f'{name}.nc'
 task=d.task.unique().tolist();assert len(task)==1
 levels=['low','high'] if task[0]=='single' else ['highlow','lowhigh']
 c=d.condition.map({levels[0]:-.5,levels[1]:.5}).to_numpy(float)
 assert np.isfinite(c).all()
 pi,plevel=pd.factorize(d.participant,sort=True);ii,ilevel=pd.factorize(d.item,sort=True)
 X=np.column_stack([np.ones(len(d)),c]+[(d['list'].to_numpy()==j).astype(float) for j in [2,3,4]])
 xr=X[:,:2];y=d.choice.to_numpy(int)
 data_hash=hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
 specification={'likelihood':'Bernoulli-logit','fixed_prior_sd':2.5,'random_sd_prior':'HalfNormal(1.5)','independent_random_components':True,'fixed_list_levels':[2,3,4],'condition_levels':levels,'random_terms':['intercept','condition']}
 if path.exists() and not force:
  meta=json.loads((modeldir/f'{name}_metadata.json').read_text())
  if 'data_sha256' in meta:assert meta['data_sha256']==data_hash,'Data changed; refit with --force.'
  if 'specification' in meta:assert meta['specification']==specification,'Model specification changed.'
  print('REUSE',name,flush=True);idata=az.from_netcdf(path)
 else:
  start=time.time()
  coords={'coefficient':['intercept','condition','list_2','list_3','list_4'], 'term':['intercept','condition'],'participant':plevel.tolist(),'item':ilevel.tolist()}
  with pm.Model(coords=coords):
   beta=pm.Normal('beta',0,2.5,dims='coefficient')
   sp=pm.HalfNormal('sd_participant',1.5,dims='term');si=pm.HalfNormal('sd_item',1.5,dims='term')
   zp=pm.Normal('z_participant',0,1,dims=('participant','term'))
   zi=pm.Normal('z_item',0,1,dims=('item','term'))
   eta=pt.dot(X,beta)+pt.sum(xr*(zp[pi]*sp+zi[ii]*si),axis=1)
   pm.Bernoulli('outcome',logit_p=eta,observed=y)
   idata=pm.sample(draws=draws,tune=tune,chains=4,cores=4,target_accept=.95,random_seed=20261106,nuts_sampler='nutpie',progressbar=False)
  diag=az.summary(idata,round_to=8);diag.to_csv(tables/f'{name}_all_parameter_diagnostics.csv')
  stats=idata.sample_stats
  meta={'model':name,'observations':len(d),'participants':len(plevel),'items':len(ilevel),'chains':4,'draws_per_chain':draws,'warmup_per_chain':tune,'seed':20261106,'divergences':int(stats.diverging.sum()),'max_rhat':float(diag.r_hat.max()),'min_ess_bulk':float(diag.ess_bulk.min()),'min_ess_tail':float(diag.ess_tail.min()),'seconds':time.time()-start,'pymc':pm.__version__,'arviz':az.__version__,'complete_unit_draws':True}
  if 'maxdepth_reached' in stats:meta['maxdepth_reached']=int(stats.maxdepth_reached.sum())
  idata.to_netcdf(path,compress=True)
  (modeldir/f'{name}_metadata.json').write_text(json.dumps(meta,indent=2))
  print('FIT',meta,flush=True)
 meta.update(data_sha256=data_hash,specification=specification)
 (modeldir/f'{name}_metadata.json').write_text(json.dumps(meta,indent=2))
 assert meta['max_rhat']<1.01 and meta['divergences']==0,'Sampling requires further work before reporting.'
 assert 'maxdepth_reached' in meta,'Tree-depth diagnostics must be available.'
 assert meta['maxdepth_reached']==0,'Maximum tree depth reached; inspect sampling.'
 b=stack(idata,'beta');sp=stack(idata,'sd_participant');si=stack(idata,'sd_item')
 nodes,weights=hermgauss(40);weights/=np.sqrt(np.pi)
 probs=[];out=[]
 for j,level in enumerate(levels):
  cc=j-.5;var=sp[:,0]**2+si[:,0]**2+cc**2*(sp[:,1]**2+si[:,1]**2)
  perlist=[]
  for li in range(4):
   mu=b[:,0]+cc*b[:,1]+(0 if li==0 else b[:,li+1])
   perlist.append(expit(mu[:,None]+np.sqrt(2*var[:,None])*nodes)@weights)
  p=np.mean(perlist,axis=0);probs.append(p)
 sign=1 if task[0]=='single' else -1
 out.append(summary(sign*100*(probs[1]-probs[0]),model=name,quantity='contrast',scale='percentage_points'))
 out.append(summary(sign*b[:,1],model=name,quantity='log_odds_contrast',scale='log_odds'))
 pd.DataFrame(out).to_csv(tables/f'{name}_contrasts.csv',index=False)
 # Retain trial-aligned posterior predictive replicates, not just cell averages.
 take=np.linspace(0,len(b)-1,1000,dtype=int);rng=np.random.default_rng(20261124)
 rp=stack(idata,'z_participant')[take]*sp[take,None,:]
 ri=stack(idata,'z_item')[take]*si[take,None,:]
 eta=b[take]@X.T+np.sum(xr[None,:,:]*(rp[:,pi,:]+ri[:,ii,:]),axis=2)
 yp=rng.binomial(1,expit(eta))
 np.savez_compressed(modeldir/f'{name}_predictive.npz',replicates=yp,participant=d.participant.to_numpy(),item=d.item.to_numpy(),condition=d.condition.to_numpy(dtype=str),observed=y)
 checks=[]
 for lev in levels:
  mask=d.condition.eq(lev).to_numpy();checks.append(summary(100*yp[:,mask].mean(axis=1),model=name,statistic='cell_choice_percent',unit=lev,observed=float(100*y[mask].mean())))
 # Descriptive posterior predictive intervals for spread/extremes, not tests.
 for grouping,index,units in [('participant',pi,plevel),('item',ii,ilevel)]:
  observed=[];replicated=[];dif_obs=[];dif_rep=[]
  for k,u in enumerate(units):
   mask=index==k;val=yp[:,mask].mean(axis=1);ov=y[mask].mean()
   checks.append(summary(100*val,model=name,statistic=grouping+'_choice_percent',unit=str(u),observed=float(100*ov)))
   observed.append(ov);replicated.append(val)
   m0=mask&(c<0);m1=mask&(c>0)
   dif_obs.append(sign*(y[m1].mean()-y[m0].mean()));dif_rep.append(sign*(yp[:,m1].mean(axis=1)-yp[:,m0].mean(axis=1)))
  observed=np.asarray(observed);replicated=np.asarray(replicated).T
  dif_obs=np.asarray(dif_obs);dif_rep=np.asarray(dif_rep).T
  for label,ov,rv in [('mean_rate_sd',np.std(observed,ddof=1),np.std(replicated,axis=1,ddof=1)),('condition_difference_sd',np.std(dif_obs,ddof=1),np.std(dif_rep,axis=1,ddof=1))]:
   checks.append(summary(100*rv,model=name,statistic=grouping+'_'+label,unit='all',observed=float(100*ov)))
 pd.DataFrame(checks).to_csv(tables/f'{name}_predictive_checks.csv',index=False)
 idata.close()
 return out
