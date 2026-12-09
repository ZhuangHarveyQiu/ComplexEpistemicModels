"""Optional refit of the four reported full-design models; saves a new run."""
from common import *
import argparse,json
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy.special import logit,expit
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'refit_full');a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
dat=pd.read_csv(DERIVED/'ratings.csv')
for e,kind in [(1,'raw'),(1,'logit'),(2,'raw'),(2,'logit')]:
 d=dat[dat.experiment==e];X=design(d.condition,d.parenthetical)
 pi,ps=pd.factorize(d.participant,sort=True);ii,it=pd.factorize(d.item,sort=True)
 cell=np.array([CONDITIONS.index(c)*2+int(p) for c,p in zip(d.condition,d.parenthetical)])
 lg=kind=='logit';y=d.rating.to_numpy(float)
 if lg:y=logit(np.clip(y/100,.001,.999))
 center=np.zeros(8);center[0]=1 if lg else 70
 name=f'e{e}_{kind}';n=4000 if name in ['e1_logit','e2_raw'] else 2000
 with pm.Model(coords={'coefficient':TERMS,'term':TERMS,'participant':ps.tolist(),'item':it.tolist(),'cell':range(8)}):
  b=pm.Normal('beta',center,2 if lg else 20,dims='coefficient')
  sp=pm.HalfNormal('sd_participant',1 if lg else 10,dims='term');si=pm.HalfNormal('sd_item',1 if lg else 10,dims='term')
  zp=pm.Normal('z_participant',0,1,dims=('participant','term'));zi=pm.Normal('z_item',0,1,dims=('item','term'))
  sig=pm.HalfNormal('sigma',2 if lg else 25,dims='cell')
  eta=pt.dot(X,b)+pt.sum(X*(zp[pi]*sp+zi[ii]*si),axis=1)
  pm.Normal('outcome',eta,sig[cell],observed=y)
  fit=pm.sample(chains=4,draws=n,tune=n,target_accept=.95,random_seed=20261106,nuts_sampler='nutpie')
 fit.to_netcdf(a.out/f'{name}.nc')
 az.summary(fit,round_to=8).to_csv(a.out/f'{name}_diagnostics.csv')

 # Same conditional predictive procedure as the original full-design fits.
 take=np.linspace(0,4*n-1,400,dtype=int);rng=np.random.default_rng(60311)
 bb=stacked(fit,'beta')[take];spv=stacked(fit,'sd_participant')[take];siv=stacked(fit,'sd_item')[take]
 rp=stacked(fit,'z_participant')[take]*spv[:,None,:];ri=stacked(fit,'z_item')[take]*siv[:,None,:]
 eta=bb@X.T+np.sum(X[None,:,:]*(rp[:,pi,:]+ri[:,ii,:]),axis=2)
 sigv=stacked(fit,'sigma')[take][:,cell];yp=rng.normal(eta,sigv)
 if lg:yp=100*expit(yp)
 yo=d.rating.to_numpy(float);checks=[]
 for c in range(8):
  mask=cell==c
  for statistic,observed,replicated in [('mean',yo[mask].mean(),yp[:,mask].mean(axis=1)),('sd',yo[mask].std(),yp[:,mask].std(axis=1)),('fraction_ge_99_5',np.mean(yo[mask]>=99.5),np.mean(yp[:,mask]>=99.5,axis=1))]:
   checks.append(summarize(replicated,statistic=statistic,cell=c,observed=float(observed)))
 pd.DataFrame(checks).to_csv(a.out/f'{name}_posterior_predictive.csv',index=False)
 (a.out/f'{name}_predictive_metadata.json').write_text(json.dumps({'predicted_fraction_outside_0_100':float(np.mean((yp<0)|(yp>100))),'seed':60311,'replicates':400},indent=2))
