"""Same priors/model as main analysis; only declared observations are omitted."""
from pathlib import Path
import argparse
import pandas as pd
from model_tools import fit
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--force',action='store_true');p.add_argument('--draws',type=int,default=2000);p.add_argument('--tune',type=int,default=2000);a=p.parse_args()
 root=Path(__file__).resolve().parents[1]
 for name in ['double_without_probably']:
  all_data=pd.read_csv(root/'data/choices.csv')
  d=all_data[all_data.task.eq('double') & ~all_data.pair.str.startswith('probably_')].copy()
  assert len(d)==1536 and d.item.nunique()==32
  d.to_csv(root/f'data/{name}.csv',index=False)
  fit(d,name,root,a.force,a.draws,a.tune)

  tab=root/'results/tables'/f'{name}_contrasts.csv'
  z=pd.read_csv(tab);z[z.quantity.eq('contrast')].to_csv(tab,index=False)
