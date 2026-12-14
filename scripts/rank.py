"""Join the candidate table with the quick velocity check and the brightness-pattern check; rank.

usage: rank.py DATA_DIR ids.txt quick.jsonl photclass.csv
"""
import sys, json, numpy as np, pandas as pd
pd.set_option('display.width', 400); pd.set_option('display.max_rows', 300)
D, idf, qf, pf = sys.argv[1:5]
ids = [int(x) for x in open(idf).read().split()]
a = pd.read_parquet(f'{D}/anchored_all.parquet'); a = a[a.source_id.isin(ids)].drop_duplicates('source_id')
q = pd.DataFrame([json.loads(l) for l in open(qf)]).drop_duplicates('source_id', keep='last')
p = pd.read_csv(pf).drop_duplicates('source_id', keep='last')
d = a.merge(q, on='source_id', how='left').merge(p[['source_id', 'g_rms', 'g_a1', 'g_a2', 'g_resid', 'g_dip90', 'g_dip270', 'bp_dip270', 'rp_dip270', 'g_coverage']], on='source_id', how='left')
# 1. velocity orbit confirmed by the individual measurements
d['rv_ok'] = (np.abs(np.log(d.blind_P / d.pub_P)) < 0.01) & (d.blind_chi2 < 0.2 * d.chi2_const) & (d.rv_err_med < 0.25 * d.pub_K) & (np.abs(np.log(d.blind_K / d.pub_K)) < 0.2) & (d.n_rv >= 12)
# 2. position wobble at the velocity period is not a chance alignment
d['astro_ok'] = (d.null_frac < 0.005) & (d.null_real > 1.5 * d.null_p99)
# 3. companion light: photocentre follows the visible star
d['dark_ok'] = (d.ratio_p16 > 0.85) & (d.ratio_p84 < 1.35) | ((d.ratio > 0.9) & (d.ratio < 1.25))
# 4. no sign of mass transfer: small tidal amplitude, no eclipse-like dip
d['detached'] = (d.g_a2 < 0.03) & (d.g_dip90.fillna(0) < 0.05) & (d.g_dip270.fillna(0) < 0.05)
# 5. primary-mass-independent light test: a single main-sequence star at the mass floor would give at least
#    beta_ms of the G light; the photocentre allows at most beta_lim (2 sigma). Conservative (faint, ZAMS-like) M_G.
_M = np.array([0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]); _G = np.array([6.0, 4.8, 4.1, 3.0, 1.8, 1.0, 0.4, -0.3, -0.8, -1.2, -1.9, -2.4, -3.3])
mg = lambda m: np.interp(m, _M, _G)
fl = 10 ** (-0.4 * (mg(d.m2_floor.clip(0.8, 15)) - d.abs_g0)); d['beta_ms'] = (fl).clip(upper=1.0)
flp = 2 * 10 ** (-0.4 * (mg((d.m2_floor / 2).clip(0.8, 15)) - d.abs_g0)); d['beta_pair'] = flp.clip(upper=1.0)
d['beta_lim'] = (1 - (d.ratio - 2 * (d.ratio - d.ratio_p16))).clip(0.02, 1.0)
d['ms_excluded'] = d.beta_ms > 1.5 * d.beta_lim
d['pair_excluded'] = d.beta_pair > 1.5 * d.beta_lim
d['score'] = d.rv_ok.astype(int) + d.astro_ok.astype(int) + d.dark_ok.astype(int) + d.detached.astype(int)
d = d.sort_values(['score', 'ms_excluded', 'pair_excluded', 'm2_floor'], ascending=False)
cols = ['source_id', 'g_mag', 'period', 'K1', 'f_spec', 'inc', 'ratio', 'ratio_p16', 'ratio_p84', 'plx_corr', 'abs_g0', 'ag', 'm2_floor', 'n_rv', 'rv_err_med', 'blind_P', 'blind_K', 'null_frac', 'g_a2', 'g_dip90', 'g_dip270', 'beta_lim', 'beta_ms', 'beta_pair', 'rv_ok', 'astro_ok', 'dark_ok', 'detached', 'ms_excluded', 'pair_excluded', 'score', 'known_cats']
print(d[cols].round(3).to_string(index=False))
d.to_csv(f'{D}/vet/ranked.csv', index=False)
print('\nfour tests + single star excluded:', int(((d.score == 4) & d.ms_excluded).sum()), '| + pair excluded:', int(((d.score == 4) & d.pair_excluded).sum()))
print('all four tests passed:', int((d.score == 4).sum()), '| three:', int((d.score == 3).sum()))
