from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
import tempfile
CACHE=Path(tempfile.gettempdir())/'e3_pair_cache';CACHE.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(CACHE/'numba'))
os.environ.setdefault('PYTENSOR_FLAGS',f'base_compiledir={CACHE}/pytensor')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
DATA=ROOT/'data';TABLES=ROOT/'results/tables';MODELS=ROOT/'models';FIGURES=ROOT/'results/figures'
RATING_PAIRS=['certainly_may','certainly_might','definitely_may','definitely_might','must_possibly','must_probably','probably_might','would_possibly']
CHOICE_PAIRS=['certainly_may','certainly_might','definitely_may','definitely_might','probably_may','probably_might']
def read_data(e):
 d=pd.read_csv(DATA/('ratings.csv' if e<3 else 'choices.csv'))
 if e<3:d=d[(d.experiment==e)&d.condition.isin(['High-Low','Low-High'])].copy();d['order']=d.condition.map({'High-Low':-.5,'Low-High':.5})
 else:d=d[d.task=='double'].copy();d['order']=d.condition.map({'highlow':-.5,'lowhigh':.5})
 return d.reset_index(drop=True)
def summarize(a,**kw):
 return {**kw,'estimate':float(np.mean(a)),'lower':float(np.quantile(a,.025)),'upper':float(np.quantile(a,.975)),'sd':float(np.std(a,ddof=1))}
def stacked(idata,name):return idata.posterior[name].stack(sample=('chain','draw')).transpose('sample',...).values
