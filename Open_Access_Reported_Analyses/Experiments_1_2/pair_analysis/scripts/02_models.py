"""Exploratory pair-specific nested-trial crossed models; see ANALYSIS_PLAN.md."""
from common import *
import argparse, json, time
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy.special import expit, logit
parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs='+', default=['e1_raw', 'e2_raw', 'e1_logit', 'e2_logit', 'e1_raw_wide', 'e2_raw_wide'])
parser.add_argument('--draws', type=int, default=2000)
parser.add_argument('--tune', type=int, default=2000)
parser.add_argument('--force', action='store_true')
args = parser.parse_args()
for name in args.models:
    assert name in ['e1_raw', 'e2_raw', 'e1_logit', 'e2_logit', 'e1_raw_wide', 'e2_raw_wide']
    path = MODELS / f'{name}.nc'
    if path.exists() and (not args.force):
        print('REUSE', name, flush=True)
        continue
    if name.endswith('wide'):
        args.draws=max(args.draws,4000)
        args.tune=max(args.tune,4000)
    start = time.time()
    e = int(name[1])
    rating = e < 3
    logscale = 'logit' in name
    wide = name.endswith('wide')
    d = read_data(e)
    pairs = RATING_PAIRS
    kk = pd.Categorical(d.pair, categories=pairs).codes
    ii, il = pd.factorize(d.item, sort=True)
    si, sl = pd.factorize(d.participant, sort=True)
    spi, sp_levels = pd.factorize(d.participant.astype(str) + '|' + d.pair, sort=True)
    o = d.order.to_numpy(float)
    par = d.parenthetical.to_numpy(float) - 0.5
    X = np.column_stack([np.ones(len(d)), o, par, o * par])
    terms = ['intercept', 'order', 'parenthetical', 'order_parenthetical']
    cell = kk * 4 + (o > 0).astype(int) * 2 + d.parenthetical.to_numpy(int)
    y = d.rating.to_numpy(float)
    if logscale:
        y = logit(np.clip(y / 100, 0.001, 0.999))
    coords = {'pair': pairs, 'term': terms, 'participant': list(range(len(sl))), 'item': list(map(int, il)), 'participant_pair': list(range(len(sp_levels))), 'list_term': [2, 3, 4]}
    coords['cell'] = list(range(len(pairs) * 4))
    raw = rating and (not logscale)
    order_mean_scale = 10 if raw else 1
    order_sd_scale = (10 if wide else 5) if raw else 1 if wide else 0.5
    randomscale = 10 if raw else 1 if logscale else 1.5
    print('START', name, 'trials', len(d), 'pair-SD prior', order_sd_scale, flush=True)
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal('alpha', 70 if raw else 1 if logscale else 0, 20 if raw else 2 if logscale else 2.5, dims='pair')
        mu = pm.Normal('order_mean', 0, order_mean_scale)
        tau = pm.HalfNormal('order_sd', order_sd_scale)
        z = pm.Normal('pair_order_z', 0, 1, dims='pair')
        slopes = pm.Deterministic('pair_order', mu + tau * z, dims='pair')
        sd_p = pm.HalfNormal('sd_participant', randomscale, dims='term')
        sd_i = pm.HalfNormal('sd_item', randomscale, dims='term')
        zp = pm.Normal('z_participant', 0, 1, dims=('participant', 'term'))
        zi = pm.Normal('z_item', 0, 1, dims=('item', 'term'))
        sd_pp = pm.HalfNormal('sd_participant_pair', 10 if raw else 1)
        zpp = pm.Normal('z_participant_pair', 0, 1, dims='participant_pair')
        eta = alpha[kk] + slopes[kk] * o + pt.sum(X * (zp[si] * sd_p + zi[ii] * sd_i), axis=1) + sd_pp * zpp[spi]
        mp = pm.Normal('parenthetical_mean', 0, 10 if raw else 1)
        tp = pm.HalfNormal('parenthetical_sd', 5 if raw else 0.5)
        mx = pm.Normal('interaction_mean', 0, 10 if raw else 1)
        tx = pm.HalfNormal('interaction_sd', 5 if raw else 0.5)
        bpar = pm.Deterministic('pair_parenthetical', mp + tp * pm.Normal('pair_parenthetical_z', 0, 1, dims='pair'), dims='pair')
        bix = pm.Deterministic('pair_order_parenthetical', mx + tx * pm.Normal('pair_interaction_z', 0, 1, dims='pair'), dims='pair')
        eta = eta + bpar[kk] * par + bix[kk] * o * par
        sigma = pm.HalfNormal('sigma', 25 if raw else 2, dims='cell')
        pm.Normal('outcome', eta, sigma[cell], observed=y)
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=4, target_accept=0.97, random_seed=20261112, nuts_sampler='nutpie', progressbar=False)
        prior = pm.sample_prior_predictive(samples=300, random_seed=20261113)
    diag = az.summary(idata, round_to=6)
    diag.to_csv(TABLES / f'{name}_all_parameter_diagnostics.csv')
    rng = np.random.default_rng(20261114)
    total = 4 * args.draws
    take = np.linspace(0, total - 1, 400, dtype=int)
    a = stacked(idata, 'alpha')[take]
    b = stacked(idata, 'pair_order')[take]
    sp = stacked(idata, 'sd_participant')[take]
    it = stacked(idata, 'sd_item')[take]
    pred = a[:, kk] + b[:, kk] * o + np.sum(X[None, :, :] * (stacked(idata, 'z_participant')[take][:, si, :] * sp[:, None, :] + stacked(idata, 'z_item')[take][:, ii, :] * it[:, None, :]), axis=2)
    pred += stacked(idata, 'sd_participant_pair')[take, None] * stacked(idata, 'z_participant_pair')[take][:, spi]
    pred += stacked(idata, 'pair_parenthetical')[take][:, kk] * par + stacked(idata, 'pair_order_parenthetical')[take][:, kk] * o * par
    yp = rng.normal(pred, stacked(idata, 'sigma')[take][:, cell])
    yp_native = 100 * expit(yp) if logscale else yp
    ppc = []
    rep_effects = []
    obs_effects = []
    for k, pair in enumerate(pairs):
        val = []
        ob = []
        for order in [-0.5, 0.5]:
            mask = (kk == k) & (o == order)
            v = yp_native[:, mask].mean(axis=1)
            ob.append(float(d.loc[mask, 'rating'].mean()))
            val.append(v)
            ppc.append(summarize(v, model=name, pair=pair, order=order, observed=ob[-1]))
        effect = val[1] - val[0]
        oe = ob[1] - ob[0]
        ppc.append(summarize(effect, model=name, pair=pair, order='contrast', observed=oe))
        rep_effects.append(effect)
        obs_effects.append(oe)
    pd.DataFrame(ppc).to_csv(TABLES / f'{name}_posterior_predictive.csv', index=False)
    pri = prior.prior_predictive.outcome.values.ravel()
    pri_native = 100 * expit(pri) if logscale else pri
    info = {'model': name, 'trials': len(d), 'pairs': len(pairs), 'participants': len(sl), 'items': len(il), 'draws_per_chain': args.draws, 'warmup_per_chain': args.tune, 'chains': 4, 'order_SD_prior_scale': order_sd_scale, 'divergences': int(idata.sample_stats.diverging.sum()), 'max_rhat': float(diag.r_hat.max()), 'min_ess_bulk': float(diag.ess_bulk.min()), 'min_ess_tail': float(diag.ess_tail.min()), 'posterior_predictive_outside_0_100': float(np.mean((yp_native < 0) | (yp_native > 100))), 'prior_predictive_native_quantiles': list(map(float, np.quantile(pri_native, [0.005, 0.5, 0.995]))), 'prior_predictive_outside_0_100': float(np.mean((pri_native < 0) | (pri_native > 100))), 'seconds': time.time() - start, 'pymc': pm.__version__, 'arviz': az.__version__}
    keep = ['alpha', 'pair_order', 'order_mean', 'order_sd', 'sd_participant', 'sd_item', 'sd_participant_pair'] + ['pair_parenthetical', 'pair_order_parenthetical', 'parenthetical_mean', 'parenthetical_sd', 'interaction_mean', 'interaction_sd', 'sigma']
    pop = az.summary(idata, var_names=keep, round_to=8)
    pop.to_csv(TABLES / f'{name}_population_diagnostics.csv')
    info.update(pop_max_rhat=float(pop.r_hat.max()), pop_min_ess_bulk=float(pop.ess_bulk.min()), pop_min_ess_tail=float(pop.ess_tail.min()))
    compact = az.InferenceData(posterior=idata.posterior[keep], sample_stats=idata.sample_stats, observed_data=idata.observed_data)
    compact.to_netcdf(path, compress=True)
    (MODELS / f'{name}_metadata.json').write_text(json.dumps(info, indent=2))
    print('DONE', json.dumps(info), flush=True)
