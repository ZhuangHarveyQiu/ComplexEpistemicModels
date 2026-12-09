"""Read originals without modifying them; validate design and audit materials."""
import hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from common import *

for p in [DERIVED,TABLES,FIGURES,MODELS,ROOT/'logs']:
    p.mkdir(parents=True,exist_ok=True)

manifest=[]
for p in sorted(list(DATA.glob('*.csv'))+list((SOURCE/'Stimuli').rglob('*.csv'))+list((SOURCE/'Stimuli').rglob('*.txt'))):
    manifest.append({'file':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size,
                     'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
pd.DataFrame(manifest).to_csv(TABLES/'source_manifest.csv',index=False)

ratings=[]
for e in [1,2]:
    raw=pd.read_csv(DATA/f'{e}_stats_ready.csv')
    d=raw[raw.Order.notna()].copy()
    d['experiment']=e
    d['participant']=f'E{e}_'+d.ID.astype(str)
    d['item']=d.Item.str.extract(r'X?(\d+)')[0].astype(int)
    d['condition']=d.Order
    d['parenthetical']=d.Parenthesis.map({'No':0,'Yes':1})
    d['rating']=pd.to_numeric(d.Rating)
    d['pair']=d['item'].map(lambda n: PAIRS[(n-1)//4])
    d['list']= d['List'].astype(int) if e==2 else d.ID.str.extract(r'_L(\d+)')[0].astype(int)
    assert not d.duplicated(['participant','item']).any()
    assert d.groupby('participant').size().eq(32).all()
    assert d['item'].nunique()==32 and d.groupby('item').size().eq(d.participant.nunique()).all()
    assert d.rating.between(0,100).all() and d.rating.eq(d.rating.round()).all()
    assert d.parenthetical.notna().all() and set(d.condition)==set(CONDITIONS)
    assert d.groupby(['condition','parenthetical']).size().nunique()==1
    assert d.groupby(['participant','condition','parenthetical']).size().eq(4).all()
    ratings.append(d[['experiment','participant','item','condition','parenthetical','rating','pair','list']])
ratings=pd.concat(ratings,ignore_index=True)
ratings.to_csv(DERIVED/'ratings.csv',index=False)
# Check the lexical mapping against all eight archived stimulus lists.
rating_materials=[]
for li in range(1,9):
    m=pd.read_csv(SOURCE/'Stimuli/Experiment 1 & 2'/f'list{li}.csv')
    m=m[m['modals']!='Filler'].copy()
    m['item']=pd.to_numeric(m['ID']).astype(int)
    for _,rr in m.iterrows():
        assert set(rr['modals'].split('/'))==set(PAIRS[(rr['item']-1)//4].split('_'))
    rating_materials.append(m)
assert sum(map(len,rating_materials))==256
print('Validated E1/E2 targets:',len(ratings))
