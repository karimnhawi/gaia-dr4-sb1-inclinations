"""Rank RV-only orbit candidates (rv_candidates.py *_cand.csv) after the astrometric test.

Keeps orbits whose wobble is clearly detected at the RV period (null test) and whose size matches a
dark companion (ratio ~ 1). Computes the true companion mass from the inclination and the primary
mass, and the main-sequence light test (would a normal star, or an equal pair, of that mass be seen?).
Usage: rv_rank.py cand.csv out.csv
"""
import sys
import numpy as np, pandas as pd

pd.set_option('display.width', 320); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)
c = pd.read_csv(sys.argv[1])
c = c[c.n_astro.fillna(0) > 0].copy()
_M = [0.5, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15]
_G = [8.6, 6.0, 4.8, 4.1, 3.0, 1.8, 1.0, 0.4, -0.3, -0.8, -1.2, -1.9, -2.4, -3.3]
mg = lambda m: np.interp(m, _M, _G)


def true_m2(fm, m1, sini):
    out = np.full(len(fm), np.nan)
    for i, (f, m, s) in enumerate(zip(fm, m1, sini)):
        if not (f > 0 and m > 0 and s > 0):
            continue
        lo, hi = 1e-3, 1e3
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if (mid * s) ** 3 / (m + mid) ** 2 < f else (lo, mid)
        out[i] = np.sqrt(lo * hi)
    return out


c['wobble_ok'] = (c.null_frac < 0.01) & (c.ti_stat > 1.5 * c.null_p99)
c['dark_ok'] = (c.ratio_p84 > 0.85) & (c.ratio_p16 < 1.25)
c['m2_true'] = true_m2(c.fm.values, c.m1.values, c.sini_p50.values)
c['beta_lim'] = (1 - (c.ratio - 2 * (c.ratio - c.ratio_p16))).clip(0.02, 1)
c['beta_ms'] = 10 ** (-0.4 * (mg(c.m2_true) - c.abs_g0))
c['beta_pair'] = 2 * 10 ** (-0.4 * (mg(c.m2_true / 2) - c.abs_g0))
c['ms_excluded'] = c.beta_ms > 1.5 * c.beta_lim
c['pair_excluded'] = c.beta_pair > 1.5 * c.beta_lim
print('tested', len(c), '| wobble detected', int(c.wobble_ok.sum()), '| + dark', int((c.wobble_ok & c.dark_ok).sum()),
      '| + m2_true>1.2', int((c.wobble_ok & c.dark_ok & (c.m2_true > 1.2)).sum()),
      '| + MS excluded', int((c.wobble_ok & c.dark_ok & (c.m2_true > 1.2) & c.ms_excluded).sum()),
      '| + pair excluded', int((c.wobble_ok & c.dark_ok & (c.m2_true > 1.2) & c.pair_excluded).sum()))
k = c[c.wobble_ok].sort_values(['dark_ok', 'm2_true'], ascending=[False, False])
cols = ['source_id', 'phot_g_mean_mag', 'abs_g0', 'bp_rp0', 'giant', 'm1', 'P', 'e', 'K', 'fm', 'chi2_red', 'n', 'n_astro', 'ti_stat', 'null_p99', 'inc', 'inc_p16', 'inc_p84',
        'ratio', 'ratio_p16', 'ratio_p84', 'm2_true', 'beta_lim', 'beta_ms', 'beta_pair', 'ms_excluded', 'pair_excluded', 'phot_variable_best_class', 'vbroad', 'ruwe',
        'in_rvs_two_body', 'known_cats']
print(k[[x for x in cols if x in k]].head(80).round(3).to_string(index=False))
c.to_csv(sys.argv[2], index=False)
