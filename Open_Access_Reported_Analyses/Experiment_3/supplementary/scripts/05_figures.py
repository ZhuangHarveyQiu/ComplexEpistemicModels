"""All six exploratory order contrasts, without selecting favorable pairs."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
p=pd.read_csv(ROOT/'results/tables/pair_order_effects.csv').query("model=='e3_choice'").set_index('pair')
b=pd.read_csv(ROOT/'results/tables/pair_bootstrap.csv').set_index('pair')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8.4,4.8))
for j,k in enumerate(p.index):
 r=p.loc[k];s=b.loc[k]
 ax.errorbar(r.estimate,j+.10,xerr=[[r.estimate-r.lower],[r.upper-r.estimate]],fmt='o',color='#253b56',capsize=3,label='Partially pooled mean and 95% CrI' if j==0 else None)
 ax.errorbar(s.estimate,j-.10,xerr=[[s.estimate-s.lower],[s.upper-s.estimate]],fmt='o',mfc='white',mec='#737373',ecolor='#999999',capsize=3,label='Observed contrast and 95% CI' if j==0 else None)
ax.set_yticks(range(len(p)),[s.replace('_',' / ') for s in p.index]);ax.invert_yaxis();ax.axvline(0,color='#777777',lw=1,ls='--')
ax.set_xlabel('High–Low minus Low–High prompt contrast (percentage points)')
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),fontsize=9,frameon=False)
ax.set_ylim(len(p)-.5,-.5)
fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'results/figures/FigureS2_pair_contrasts.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
