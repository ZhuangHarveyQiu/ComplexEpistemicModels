from common import *
d=pd.read_csv(DERIVED/'ratings.csv')
d.groupby(['experiment','pair','condition']).rating.agg(['count','mean','std']).reset_index().to_csv(TABLES/'combination_arrangement_means.csv',index=False)
z=d[d.condition.isin(['High-Low','Low-High'])].groupby(['experiment','pair','condition']).rating.mean().unstack('condition')
z['estimate']=z['Low-High']-z['High-Low']
z.reset_index().to_csv(ROOT/'pair_analysis/results/tables/observed_pair_order_effects.csv',index=False)
