"""Freshly fit the two primary models; omit --force to reuse saved full draws."""
from pathlib import Path
import argparse
import pandas as pd
from model_tools import fit
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--force',action='store_true');p.add_argument('--draws',type=int,default=2000);p.add_argument('--tune',type=int,default=2000);a=p.parse_args()
 root=Path(__file__).resolve().parents[1];d=pd.read_csv(root/'data/choices.csv')
 for task in ['single','double']:fit(d[d.task.eq(task)].copy(),task,root,a.force,a.draws,a.tune)
