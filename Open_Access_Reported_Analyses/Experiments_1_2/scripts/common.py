"""Paths, transparent contrast coding, and summary helpers."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'inputs'  # self-contained publication inputs
DATA = SOURCE / 'Data_Analysis'
DERIVED = ROOT / 'data_derived'
TABLES = ROOT / 'results/tables'
FIGURES = ROOT / 'results/figures'
MODELS = ROOT / 'results/models'
CONDITIONS = ['High', 'High-Low', 'Low-High', 'Low']
PAIRS = ['must_probably', 'would_possibly', 'probably_might', 'certainly_may',
         'definitely_may', 'definitely_might', 'certainly_might', 'must_possibly']
TERMS = ['intercept','high_vs_low','nested_vs_single','order','parenthetical',
         'high_vs_low:parenthetical','nested_vs_single:parenthetical','order:parenthetical']

def design(condition, parent):
    """Balanced full factorial. Parenthetical absent=-.5, present=+.5.
    H-L vector [1,0,0,-1]; nested-single [-.5,.5,.5,-.5];
    LH-HL [0,-.5,.5,0]. Interactions are products. Full rank.
    Cell differences, rather than coefficient labels, define all results.
    """
    c = np.array([CONDITIONS.index(x) for x in condition])
    p = np.asarray(parent, float) - .5
    base = np.column_stack([np.ones(len(c)), np.array([1,0,0,-1])[c],
                            np.array([-.5,.5,.5,-.5])[c], np.array([0,-.5,.5,0])[c]])
    return np.column_stack([base, base*p[:,None]])

GRID = pd.DataFrame([(c,p) for c in CONDITIONS for p in [0,1]], columns=['condition','parenthetical'])
XGRID = design(GRID.condition, GRID.parenthetical)

def summarize(draws, **labels):
    a = np.asarray(draws)
    return {**labels, 'estimate': float(a.mean()), 'sd': float(a.std(ddof=1)),
            'lower': float(np.quantile(a,.025)), 'upper': float(np.quantile(a,.975))}

def contrast_vectors():
    """The complete, finite planned contrast family (length-eight cell weights)."""
    rows = {}
    def w(c,p):
        return np.array([(float(cc==c) * (1 if p is None else float(pp==p)) /
                          (2 if p is None else 1)) for cc,pp in GRID.itertuples(index=False)])
    for p,label in [(None,'average'),(0,'absent'),(1,'present')]:
        rows[f'order_LH_minus_HL__{label}'] = w('Low-High',p)-w('High-Low',p)
    for c in CONDITIONS:
        rows[f'parenthetical__{c}'] = w(c,1)-w(c,0)
    rows['parenthetical_Low_minus_High'] = rows['parenthetical__Low']-rows['parenthetical__High']
    rows['order_by_parenthetical'] = rows['order_LH_minus_HL__present']-rows['order_LH_minus_HL__absent']
    for c in ['High-Low','Low-High']:
        rows[f'{c}_minus_High'] = w(c,None)-w('High',None)
        rows[f'{c}_minus_Low'] = w(c,None)-w('Low',None)
    return {k:v for k,v in rows.items() if k not in ['parenthetical__High-Low','parenthetical__Low-High']}

def stacked(idata, name):
    return idata.posterior[name].stack(sample=('chain','draw')).transpose('sample',...).values
