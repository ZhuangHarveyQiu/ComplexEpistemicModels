"""Optional NumPyro refit: six Gaussian logit-rating BF models only."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import jax,jax.numpy as jnp
import numpyro,numpyro.distributions as dist
from numpyro.infer import MCMC,NUTS
from numpyro.diagnostics import summary
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'refit_focused');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
def lmm_model(X, order, subj, item, n_s, n_i, prior_sd, y=None):
    k = X.shape[1]
    b0 = numpyro.sample("b0", dist.Normal(0.0, 2.5))
    b = numpyro.sample("b", dist.Normal(jnp.zeros(k), prior_sd * jnp.ones(k)))
    sd_s = numpyro.sample("sd_subj", dist.HalfNormal(jnp.ones(2)))
    sd_i = numpyro.sample("sd_item", dist.HalfNormal(jnp.ones(2)))
    zs = numpyro.sample("zs", dist.Normal(jnp.zeros((n_s, 2)), 1.0))
    zi = numpyro.sample("zi", dist.Normal(jnp.zeros((n_i, 2)), 1.0))
    us, ui = zs * sd_s, zi * sd_i
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    mu = (b0 + X @ b + us[subj, 0] + us[subj, 1] * order
          + ui[item, 0] + ui[item, 1] * order)
    numpyro.sample("y", dist.Normal(mu, sigma), obs=y)



for e in [1,2]:
 d=pd.read_csv(ROOT/f'inputs/Data_Analysis/{e}_stats_ready.csv');d=d[d.Order.isin(['High-Low','Low-High'])].copy()
 o=np.where(d.Order=='Low-High',.5,-.5);par=np.where(d.Parenthesis=='Yes',.5,-.5);X=jnp.array(np.column_stack([o,par]))
 s=pd.Categorical(d.ID).codes;i=pd.Categorical(d.Item.astype(str).str.split('_').str[0]).codes
 v=np.clip(d.Rating.to_numpy(float)/100,.001,.999);y=jnp.array(np.log(v/(1-v)))
 for j,sd in enumerate([.5,1.,2.]):
  fit=MCMC(NUTS(lmm_model,target_accept_prob=.95),num_warmup=1000,num_samples=1500,num_chains=2,chain_method='sequential')
  fit.run(jax.random.PRNGKey(20261106+3*j+e),X,jnp.array(o),jnp.array(s),jnp.array(i),int(s.max()+1),int(i.max()+1),sd,y=y)
  draws=fit.get_samples();np.savez_compressed(a.out/f'samples_exp{e}_logit_prior{sd}.npz',b_order=np.asarray(draws['b'])[:,0],b0=np.asarray(draws['b0']))
  di=summary(fit.get_samples(group_by_chain=True));(a.out/f'diagnostics_exp{e}_{sd}.json').write_text(json.dumps({k:{kk:np.asarray(vv).tolist() for kk,vv in v.items()} for k,v in di.items()}))
