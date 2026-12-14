"""Check wobble-only (astrometric) orbits against the per-transit RVs.

If the companion is dark, the photocentre orbit is the star's orbit, so the astrometry predicts the
RV semi-amplitude: K_pred = 2 pi (a0/plx) sin i / (P sqrt(1-e^2)). With P, e, T0 held at the
astrometric values the RVs are fitted for K (linear), and K_fit is compared with K_pred.
Sources whose RVs were not kept as variable get only the summary test (peak-to-peak vs 2 K_pred).
Usage: blind_rvcheck.py DATA blind.parquet rvs_dir OUT.csv
"""
import glob, sys
import numpy as np, pandas as pd, pyarrow.dataset as ds
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch.orbit import J2010_TO_REF_DAYS, K_CONST, kepler_E

D, B, RVS, OUT = sys.argv[1:5]
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)
b = pd.read_parquet(B)
b['K_pred'] = K_CONST * (b.a0 / b.plx_corr) * np.sin(np.radians(b.inc)) / (b.P * np.sqrt(1 - b.e**2))
ids = b.source_id.values
summ = ds.dataset(f'{RVS}/summary').to_table(filter=ds.field('source_id').isin(ids)).to_pandas()
ep = ds.dataset(f'{RVS}/epochs').to_table(filter=ds.field('source_id').isin(ids)).to_pandas()
b = b.merge(summ.add_prefix('ep_').rename(columns={'ep_source_id': 'source_id'}), on='source_id', how='left')


def nu_of(t, P, e, T0):
    M = 2 * np.pi * ((t - T0) / P % 1.0)
    E = kepler_E(M, e)  # shared safeguarded solver (plain Newton from E = M failed at high e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


rows = []
for sid, g in ep.groupby('source_id'):
    s = b[b.source_id == sid].iloc[0]
    t = g.t.values - J2010_TO_REF_DAYS; v = g.rv.values; w = 1 / np.sqrt(g.rv_err.values**2 + 0.5**2)
    nu = nu_of(t, s.P, s.e, s.T0)
    X = np.column_stack([np.ones_like(t), np.cos(nu), np.sin(nu)])
    beta, *_ = np.linalg.lstsq(X * w[:, None], v * w, rcond=None)
    cov = np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))
    K = np.hypot(beta[1], beta[2]); Kerr = np.sqrt((beta[1]**2 * cov[1, 1] + beta[2]**2 * cov[2, 2]) / max(K**2, 1e-9))
    c2 = float((((v - X @ beta) * w) ** 2).sum()); c0 = float((((v - np.average(v, weights=w**2)) * w) ** 2).sum())
    rows.append(dict(source_id=sid, K_fit=K, K_fit_err=Kerr, rv_chi2_orbit=c2, rv_chi2_const=c0, rv_n=len(v)))
b = b.merge(pd.DataFrame(rows), on='source_id', how='left') if rows else b
b['verdict'] = np.select(
    [b.K_fit.notna() & (np.abs(b.K_fit - b.K_pred) < 3 * b.K_fit_err + 0.2 * b.K_pred),
     b.K_fit.notna() & (b.K_fit < 0.5 * b.K_pred),
     b.K_fit.isna() & b.ep_n.notna() & (b.ep_ptp < b.K_pred),
     b.ep_n.isna()],
    ['RV_CONFIRMS', 'RV_TOO_SMALL', 'RV_CONSTANT', 'no_epoch_RVs'], 'other')
print(b.verdict.value_counts().to_string())
cols = ['source_id', 'g_mag', 'P', 'e', 'a0', 'plx_corr', 'inc', 'fm_corr', 'm1', 'm2_dark', 'K_pred', 'K_fit', 'K_fit_err', 'rv_n', 'rv_chi2_orbit', 'rv_chi2_const',
        'ep_n', 'ep_ptp', 'ep_err_med', 'ep_chi2_red', 'verdict', 'known_cats']
print(b.sort_values(['verdict', 'm2_dark'], ascending=[True, False])[[c for c in cols if c in b]].round(2).to_string(index=False))
b.to_csv(OUT, index=False)
