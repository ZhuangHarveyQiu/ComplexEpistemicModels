"""Rebuild retained target data and material metadata from archived inputs."""
from pathlib import Path
import re,json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for li in range(1,5):
 text=(ROOT/f'materials/completed_version_list{li}_edited.txt').read_text()
 for match in re.finditer(r'\[\[ID:(\d+)_(high_low|low_high|high|low)\]\]\s*(.*?)\[\[Choices\]\]\s*(.*?)(?=\[\[PageBreak\]\])',text,re.S):
  item,condition,prompt,choices=match.groups()
  rows.append(dict(list=li,item=int(item),condition=condition.replace('_',''),prompt=prompt.strip(),choices=choices.strip()))
mat=pd.DataFrame(rows);assert len(mat)==192 and not mat.duplicated(['list','item']).any()
pairs=['certainly_may','certainly_might','definitely_may','definitely_might','probably_may','probably_might']
pairmap={}
for r in mat.loc[mat.condition.eq('highlow')].itertuples(index=False):
 found=[p for p in pairs if re.search(r'\b'+p.replace('_',r'\s+')+r'\b',r.prompt.lower())]
 assert len(found)==1,(r.item,found)
 pairmap[r.item]=found[0]
all_data=[]
for task in ['single','double']:
 d=pd.read_csv(ROOT/f'data/3_stats_ready_{task}.csv').rename(columns={'id':'participant','random':'list'})
 d['task']=task;d['pair']=d.item.map(pairmap)
 check=d.merge(mat[['list','item','condition']],on=['list','item'],suffixes=('','_material'),validate='many_to_one')
 assert (check.condition==check.condition_material).all()
 assert d.groupby('participant').size().eq(24).all()
 all_data.append(d)
d=pd.concat(all_data,ignore_index=True)
assert len(d)==4608 and d.participant.nunique()==96 and not d.duplicated(['participant','item']).any()
assert d.choice.isin([0,1]).all() and d.mean_accuracy.gt(.9).all()
assert d.groupby('list').participant.nunique().eq(24).all()
d.to_csv(ROOT/'data/choices.csv',index=False)
mat['pair']=mat.item.map(pairmap)
mat.to_csv(ROOT/'materials/target_versions.csv',index=False)
pd.DataFrame({'item':list(pairmap),'pair':list(pairmap.values())}).sort_values('item').to_csv(ROOT/'data/item_metadata.csv',index=False)
print('Validated 96 participants, 4608 retained trials, 192 material versions.')
