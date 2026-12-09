"""Publication figure on the probability scale, using observed rates and CIs."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
d=pd.read_csv(ROOT/'results/tables/bootstrap.csv').set_index('quantity')
fig,axes=plt.subplots(1,2,figsize=(8.4,4.0),sharey=True)
for ax,levs,title in zip(axes,[['high','low'],['highlow','lowhigh']],['A  Single expressions','B  Complex expressions']):
 labels={'high':'High','low':'Low','highlow':'High–Low','lowhigh':'Low–High'}
 for j,lev in enumerate(levs):
  r=d.loc['p_'+lev]
  ax.errorbar(j,r.estimate,yerr=[[r.estimate-r.lower],[r.upper-r.estimate]],fmt='o',color='#253b56',capsize=4,ms=7,lw=1.5)
  ax.text(j,r.upper+3,f'{r.estimate:.2f}%',ha='center',va='bottom',fontsize=10)
 ax.set_xticks([0,1],[labels[x] for x in levs]);ax.set_xlim(-.55,1.55);ax.set_ylim(0,105)
 ax.set_title(title,loc='left',fontsize=12);ax.set_xlabel('Prompt condition')
 ax.spines[['top','right']].set_visible(False);ax.set_yticks(np.arange(0,101,20))
 ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Larger-vote alternative chosen (%)')
fig.tight_layout(w_pad=4)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'results/figures/Figure3_choices.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
