from pathlib import Path
from zipfile import ZipFile
import re,json,csv,hashlib,sys
import numpy as np,pandas as pd,arviz as az
P=Path(__file__).resolve().parent
R=P/'validation';R.mkdir(exist_ok=True)
A=P/'Experiments_1_2';B=P/'Experiment_3';T=A/'results/tables';PT=A/'pair_analysis/results/tables';BT=B/'main_text/results/tables';ST=B/'supplementary/results/tables'
tables={}
for path in (P/'manuscript_tables').glob('Table_*.csv'):
 with path.open() as f:tables[path.stem.removeprefix('Table_')]=list(csv.reader(f))
def nums(s):return [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',str(s).replace('−','-'))]
checks=[]
def check(name,row,col,expected,dp=2):
 actual=nums(tables[name][row][col]);exp=np.asarray(expected if isinstance(expected,(list,tuple,np.ndarray)) else [expected],float)
 assert len(actual)==len(exp),(name,row,col,actual,exp)
 assert np.all(np.abs(np.array(actual)-exp) <= .5*10**(-dp)+1e-7),(name,row,col,actual,exp)
 checks.append(dict(table=name,row=row,column=col,actual=tables[name][row][col]))
def vec(row):return [row.estimate,row.lower,row.upper]
obs=pd.read_csv(T/'reported_contrasts.csv');full=pd.read_csv(T/'full_design_model_contrasts.csv');cells=pd.read_csv(T/'reported_cell_means.csv')
keys=['High_minus_Low','High-Low_minus_High','Low-High_minus_High','High-Low_minus_Low','Low-High_minus_Low','order_LH_minus_HL__average','order_LH_minus_HL__absent','order_LH_minus_HL__present','order_by_parenthetical','parenthetical__High','parenthetical__Low','parenthetical_Low_minus_High']
conditions=['High','High-Low','Low-High','Low']
for e in [1,2]:
 for j,c in enumerate(conditions):
  row=(e-1)*4+j+1;check('A1',row,0,e)
  pair=[]
  for p in [0,1]:
   rr=cells[(cells.experiment==e)&(cells.condition==c)&(cells.parenthetical==p)].iloc[0];check('A1',row,p+2,vec(rr));pair.append(rr.estimate)
  check('A1',row,4,np.mean(pair))
 for j,k in enumerate(keys,1):
  o=obs[(obs.experiment==e)&(obs.contrast==k)].iloc[0];f=full[(full.model==f'e{e}_logit')&(full.contrast==k)].iloc[0];raw=full[(full.model==f'e{e}_raw')&(full.contrast==k)].iloc[0]
  name='A2'+('a' if e==1 else 'b');check(name,j,1,o.estimate);check(name,j,2,[o.lower,o.upper]);check(name,j,3,vec(f))
  name='A3'+('a' if e==1 else 'b');check(name,j,1,vec(raw));check(name,j,2,vec(f))
bf=pd.read_csv(T/'focused_BFs.csv')
for i,rw in enumerate(bf.itertuples(index=False),1):
 check('A4',i,0,rw.experiment);check('A4',i,1,rw.prior_sd);check('A4',i,2,rw.BF01)
w=pd.read_csv(T/'single_modal_descriptives.csv')
for i,row in enumerate(tables['A5'][1:],1):
 for e in [1,2]:
  rw=w[(w.modal==row[0])&(w.experiment==e)].iloc[0];check('A5',i,1+(e-1)*2,rw['count']);check('A5',i,2+(e-1)*2,rw['mean'])
means=pd.read_csv(T/'combination_arrangement_means.csv');pairs=sorted(means.pair.unique())
for i,row in enumerate(tables['A6'][1:],1):
 e=int(row[0]);pair=row[2].replace(' / ','_')
 for j,c in enumerate(conditions,3):check('A6',i,j,means[(means.experiment==e)&(means.pair==pair)&(means.condition==c)]['mean'].iloc[0])
pair=pd.read_csv(PT/'pair_order_effects_all_scales.csv');diff=pd.read_csv(PT/'all_between_pair_contrasts.csv');obpair=pd.read_csv(PT/'observed_pair_order_effects.csv')
for e in [1,2]:
 name='A7'+('a' if e==1 else 'b')
 for i,p in enumerate(pairs,1):
  check(name,i,1,obpair[(obpair.experiment==e)&(obpair.pair==p)].estimate.iloc[0])
  for col,kind in enumerate(['raw','raw_wide','logit'],2):check(name,i,col,vec(pair[(pair.model==f'e{e}_{kind}')&(pair.pair==p)].iloc[0]))
 name='A8'+('a' if e==1 else 'b')
 for i,row in enumerate(tables[name][1:],1):
  aa,bb=[int(x)-1 for x in nums(row[0])]
  for col,kind in enumerate(['raw','raw_wide','logit'],1):check(name,i,col,vec(diff[(diff.model==f'e{e}_{kind}')&(diff.pair_A==pairs[aa])&(diff.pair_B==pairs[bb])].iloc[0]))
# Sampling and posterior predictive summaries use archived full diagnostic records.
for i,row in enumerate(tables['A9'][1:],1):
 family,name=row[:2];name=name.replace(' ','_');modelroot=A/('results/models' if family=='Full' else 'pair_analysis/results/models');meta=json.loads((modelroot/f'{name}_metadata.json').read_text())
 diag=pd.read_csv((T if family=='Full' else PT)/f'{name}_{"parameter_diagnostics" if family=="Full" else "all_parameter_diagnostics"}.csv')
 if family=='Full':
  idata=az.from_netcdf(modelroot/f'{name}.nc');rh=float(az.rhat(idata).to_array().max());idata.close()
 else:rh=float(diag.r_hat.max())
 for j,v in [(2,meta['warmup_per_chain']),(3,meta['draws_per_chain'])]:check('A9',i,j,v)
 check('A9',i,4,rh,4)
 for j,v in [(5,diag.ess_bulk.min()),(6,diag.ess_tail.min()),(7,meta['divergences'])]:check('A9',i,j,v,0 if '.' not in row[j] else 2)
foc=json.loads((A/'focused/output/results.json').read_text())
for i,row in enumerate(tables['A10'][1:],1):
 e=int(row[0]);sd=float(row[1]);rw=next(x for x in foc if x['fit']==f'exp{e}_logit' and x['prior_sd']==sd);check('A10',i,2,rw['rhat_max'],4);check('A10',i,3,rw['ess_min'])
for i,row in enumerate(tables['A11'][1:],1):
 e,kind=row[:2];name=f'e{e}_{kind}';pp=pd.read_csv(T/f'{name}_posterior_predictive.csv');meta=json.loads((A/f'results/models/{name}_metadata.json').read_text())
 for j,s in [(2,'mean'),(3,'sd'),(4,'fraction_ge_99_5')]:
  z=pp[pp.statistic==s];check('A11',i,j,[sum(z.observed.between(z.lower,z.upper)),8])
 check('A11',i,5,100*meta['predicted_fraction_outside_0_100'])
for i,row in enumerate(tables['A12'][1:],1):
 name=row[0].replace(' ','_');pp=pd.read_csv(PT/f'{name}_posterior_predictive.csv');z=pp[pp.order.eq('contrast')];meta=json.loads((A/f'pair_analysis/results/models/{name}_metadata.json').read_text());check('A12',i,1,[sum(z.observed.between(z.lower,z.upper)),8]);check('A12',i,2,100*meta['posterior_predictive_outside_0_100'])
bc=pd.read_csv(BT/'bootstrap.csv').set_index('quantity');cc=pd.read_csv(BT/'cell_counts.csv').set_index('condition')
for i,cond in enumerate(['high','low','highlow','lowhigh'],1):
 rw=cc.loc[cond]
 for j,key in [(1,'sum'),(2,'other'),(3,'count')]:check('B1',i,j,rw[key])
 check('B1',i,4,vec(bc.loc['p_'+cond]))
for i,task in enumerate(['single','double'],1):
 pp=pd.read_csv(BT/f'{task}_contrasts.csv').set_index('quantity');check('B2',i,1,vec(bc.loc[task+'_contrast']));check('B2',i,2,vec(pp.loc['contrast']));check('B2',i,3,vec(pp.loc['log_odds_contrast']))
 original=pd.read_csv(ST/'original_brms_contrasts.csv').set_index('task');check('B3',i,1,vec(original.loc[task]));check('B3',i,2,vec(pp.loc['log_odds_contrast']))
sub=pd.read_csv(ST/'double_without_probably_contrasts.csv').iloc[0];check('B4',1,1,1536);check('B4',1,2,32);check('B4',1,3,vec(sub))
pp=pd.read_csv(ST/'pair_order_effects.csv');bs=pd.read_csv(ST/'pair_bootstrap.csv');oc=pd.read_csv(ST/'pair_observed_contrasts.csv');dd=pd.read_csv(ST/'pair_differences.csv')
for i,row in enumerate(tables['B5'][1:],1):
 p=row[0].replace(' / ','_');rr=oc[oc.pair==p].iloc[0];check('B5',i,1,rr.highlow);check('B5',i,2,rr.lowhigh);check('B5',i,3,vec(bs[bs.pair==p].iloc[0]))
 for col,model in [(4,'e3_choice'),(5,'e3_choice_wide')]:check('B5',i,col,vec(pp[(pp.pair==p)&(pp.model==model)].iloc[0]))
for i,row in enumerate(tables['B6'][1:],1):
 aa,bb=[p.replace(' / ','_') for p in row[0].split(' − ')]
 for col,model in [(1,'e3_choice'),(2,'e3_choice_wide')]:check('B6',i,col,vec(dd[(dd.pair_A==aa)&(dd.pair_B==bb)&(dd.model==model)].iloc[0]))
for i,(root,name) in enumerate([(B/'main_text','single'),(B/'main_text','double'),(B/'supplementary','double_without_probably'),(B/'supplementary','e3_choice'),(B/'supplementary','e3_choice_wide')],1):
 meta=json.loads((root/f'models/{name}_metadata.json').read_text());diag=pd.read_csv(root/f'results/tables/{name}_all_parameter_diagnostics.csv')
 for j,v in [(1,meta['warmup_per_chain']),(2,meta['draws_per_chain'])]:check('B7',i,j,v)
 check('B7',i,3,diag.r_hat.max(),4)
 for j,v in [(4,diag.ess_bulk.min()),(5,diag.ess_tail.min()),(6,meta['divergences'])]:check('B7',i,j,v)
for i,row in enumerate(tables['B8'][1:],1):
 task='single' if row[0]=='Single' else 'double';pp=pd.read_csv(BT/f'{task}_predictive_checks.csv')
 name=row[1];mapping={'Participant rate SD':'participant_mean_rate_sd','Participant contrast SD':'participant_condition_difference_sd','Item rate SD':'item_mean_rate_sd','Item contrast SD':'item_condition_difference_sd'}
 z=pp[(pp.statistic=='cell_choice_percent')&(pp.unit==name.split()[-1])] if name.startswith('Cell') else pp[pp.statistic==mapping[name]]
 rw=z.iloc[0];check('B8',i,2,rw.observed);check('B8',i,3,[rw.lower,rw.upper])
assert len(tables)==24,len(tables)
report={'numeric_cells_verified':len(checks),'appendix_tables_verified':len(tables),'all_analyses_within_selected_scope':True}
(R/'Numbers_Verified.json').write_text(json.dumps(report,indent=2));pd.DataFrame(checks).to_csv(R/'Verified_Table_Cells.csv',index=False)
print(report)
