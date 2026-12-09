"""Rebuild every reported E1/E2 table and figure; never fits a model."""
from common import *
import os,json
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'logs/matplotlib'))
import xarray as xr
from scipy import stats
from scipy.special import logit,ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pd.read_csv(DERIVED/'ratings.csv');boot=np.load(MODELS/'bootstrap_rating_cells.npz')
rows=[];means=[];full=[];diag=[];bf=[];words=[]
weights=contrast_vectors();weights={'High_minus_Low':np.array([.5,.5,0,0,0,0,-.5,-.5]),**weights}
for e in [1,2]:
 d=r[r.experiment==e];v=np.array([d[(d.condition==c)&(d.parenthetical==p)].rating.mean() for c,p in GRID.itertuples(index=False)])
 ss=boot[f'e{e}_all_items']
 for key,w in weights.items():
  s=summarize(ss@w,experiment=e,contrast=key);s['estimate']=float(v@w);s.pop('prob_positive',None);rows.append(s)
 for j,g in GRID.iterrows():
  z=summarize(ss[:,j],experiment=e,**g.to_dict());z['estimate']=v[j];z.pop('prob_positive',None);means.append(z)
 for p in sorted(MODELS.glob(f'e{e}_*.nc')):
  name=p.stem;ds=xr.open_dataset(p,group='posterior',engine='h5netcdf');b=ds.beta.values.reshape(-1,8);m=b@XGRID.T
  for key,w in weights.items():full.append(summarize(m@w,experiment=e,model=name,scale='logit_rating' if name.endswith('logit') else 'rating_points',contrast=key))
  ds.close();diag.append(json.loads((MODELS/f'{name}_metadata.json').read_text()))
 # Single-modal means are contextual descriptive ratings, not invariant lexical constants.
 dd=d[d.condition.isin(['High','Low'])].copy();dd['modal']=[p.split('_')[0 if c=='High' else 1] for p,c in zip(dd.pair,dd.condition)]
 ww=dd.groupby('modal').rating.agg(['count','mean','std']).reset_index();ww['experiment']=e;words.extend(ww.to_dict('records'))
 for sd in [.5,1.,2.]:
  a=np.load(ROOT/f'focused/output/samples_exp{e}_logit_prior{sd}.npz')['b_order'];a=a.astype(float)
  z={'experiment':e,'prior_sd':sd};z['BF01']=float(stats.gaussian_kde(a)([0])[0]/stats.norm.pdf(0,scale=sd));bf.append(z)
pd.DataFrame(rows).to_csv(TABLES/'reported_contrasts.csv',index=False)
pd.DataFrame(means).to_csv(TABLES/'reported_cell_means.csv',index=False)
pd.DataFrame(full).sort_values(['model','contrast']).to_csv(TABLES/'full_design_model_contrasts.csv',index=False)
pd.DataFrame(diag).sort_values('model').to_csv(TABLES/'full_design_diagnostics.csv',index=False)
pd.DataFrame(bf).to_csv(TABLES/'focused_BFs.csv',index=False)
pd.DataFrame(words).to_csv(TABLES/'single_modal_descriptives.csv',index=False)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.bbox':'tight'})
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(FIGURES/f'{name}.{ext}',dpi=300)
 plt.close(fig)
for e in [1,2]:
 fig,ax=plt.subplots(figsize=(6.5,3.8));cc=pd.DataFrame(means);cc=cc[cc.experiment==e]
 for p,offset,color,marker,label in [(0,-.12,'#0072B2','o','Without parenthetical'),(1,.12,'#D55E00','s','With parenthetical')]:
  z=cc[cc.parenthetical==p].set_index('condition').loc[CONDITIONS]
  ax.errorbar(np.arange(4)+offset,z.estimate,yerr=[z.estimate-z.lower,z.upper-z.estimate],fmt=marker,color=color,capsize=4,label=label)
  for j,(y,lo,hi) in enumerate(zip(z.estimate,z.lower,z.upper)):ax.annotate(f'{y:.2f}',(j+offset,hi if p==0 else lo),xytext=(0,5 if p==0 else -13),textcoords='offset points',ha='center',fontsize=9)
 ax.set(xticks=np.arange(4),xticklabels=['High','High–Low','Low–High','Low'],ylim=(0,100),ylabel='Mean event-probability rating',xlabel='Arrangement of epistemic expressions')
 ax.legend(frameon=False,loc='lower left',fontsize=10);fig.tight_layout();save(fig,f'Figure{e}_E{e}_ratings')
# All eight pairs in separate panels; all pointwise CrIs, none selectively highlighted.
pairroot=ROOT/'pair_analysis/results/tables';pe=pd.read_csv(pairroot/'posterior_pair_order_effects.csv');obs=pd.read_csv(pairroot/'observed_pair_order_effects.csv')
fig,axs=plt.subplots(1,2,figsize=(9,4.8),sharey=True)
pairs=sorted(r.pair.unique());labels=[x.replace('_',' / ') for x in pairs]
for e,ax in zip([1,2],axs):
 z=pe[pe.model==f'e{e}_raw'].set_index('pair').loc[pairs];o=obs[obs.experiment==e].set_index('pair').loc[pairs];y=np.arange(8)
 ax.axvline(0,color='.6',ls=':',lw=1);ax.errorbar(z.estimate,y+.10,xerr=[z.estimate-z.lower,z.upper-z.estimate],fmt='o',color='#0072B2',capsize=3,label='Model mean and 95% CrI')
 ax.plot(o.estimate,y-.10,'o',mfc='white',mec='.35',label='Observed difference');ax.set(yticks=y,yticklabels=labels,xlabel='Low–High minus High–Low\n(rating points)',title=f'Experiment {e}',xlim=(-7,10));# Shared y-axis is inverted once below.
axs[0].invert_yaxis();h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,frameon=False,loc='lower center',bbox_to_anchor=(.61,.005),ncol=2,fontsize=9);fig.tight_layout(rect=(0,.09,1,1));save(fig,'FigureS1_pair_order_effects')
print('Rebuilt reported contrasts, saved-model summaries, focused BFs and all figures.')

# Main-table exports, directly linked to the manuscript captions.
import re
material=[]
for li in range(1,9):
 d=pd.read_csv(SOURCE/f'Stimuli/Experiment 1 & 2/list{li}.csv');z=d[d.ID.astype(str)=='1'].iloc[0]
 material.append({'arrangement':z['order'],'parenthetical':z.parenthesis,'reply':re.findall(r'"([^"]+)"',z['Revised.Stimuli'])[1]})
pd.DataFrame(material).to_csv(TABLES/'Table3_Janet_versions.csv',index=False)
for e in [1,2]:
 a=pd.DataFrame(rows);a=a[(a.experiment==e)&~a.contrast.isin(['parenthetical__High-Low','parenthetical__Low-High'])].copy();bb=pd.DataFrame(full);bb=bb[bb.model==f'e{e}_logit'][['contrast','estimate','lower','upper']].rename(columns={'estimate':'logit_estimate','lower':'logit_lower','upper':'logit_upper'})
 a.merge(bb,on='contrast',validate='one_to_one').to_csv(TABLES/f'Table{e+3}_Experiment{e}_contrasts.csv',index=False)
