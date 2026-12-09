from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
for p in list((R/'Experiments_1_2').rglob('results/tables/*.csv'))+list((R/'Experiment_3').rglob('results/tables/*.csv')):
 d=pd.read_csv(p)
 drop=[c for c in d.columns if c in ['prob_positive','fraction_replicates_positive']]
 if 'diagnostics' in p.name:drop += [c for c in d.columns if c in ['mean','sd'] or c.startswith('hdi_')]
 if drop:d.drop(columns=list(set(drop))).to_csv(p,index=False)

import shutil
for cache in R.rglob('__pycache__'):
 if cache.is_dir():shutil.rmtree(cache)
