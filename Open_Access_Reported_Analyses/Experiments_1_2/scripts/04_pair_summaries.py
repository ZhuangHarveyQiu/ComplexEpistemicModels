"""Summaries from compact saved pair draws; requires only summary dependencies."""
from common import ROOT,summarize
import numpy as np,pandas as pd,xarray as xr,json
from itertools import combinations
P=ROOT/'pair_analysis';T=P/'results/tables';M=P/'results/models'
rows=[];diffs=[];diag=[]
for f in sorted(M.glob('e*.nc')):
 ds=xr.open_dataset(f,group='posterior',engine='h5netcdf');pairs=list(ds.pair.values);b=ds.pair_order.values.reshape(-1,len(pairs));name=f.stem;e=int(name[1])
 for k,pair in enumerate(pairs):rows.append(summarize(b[:,k],model=name,experiment=e,pair=pair,scale='logit_rating' if 'logit' in name else 'rating_points'))
 for j,k in combinations(range(len(pairs)),2):diffs.append(summarize(b[:,j]-b[:,k],model=name,experiment=e,pair_A=pairs[j],pair_B=pairs[k]))
 ds.close();diag.append(json.loads(f.with_name(f.stem+'_metadata.json').read_text()))
pd.DataFrame(rows).to_csv(T/'pair_order_effects_all_scales.csv',index=False)
pd.DataFrame(rows).query("scale=='rating_points'").to_csv(T/'posterior_pair_order_effects.csv',index=False)
pd.DataFrame(diffs).to_csv(T/'all_between_pair_contrasts.csv',index=False)
pd.DataFrame(diag).to_csv(T/'model_diagnostics.csv',index=False)
