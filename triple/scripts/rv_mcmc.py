#!/usr/bin/env python
"""MCMC of the outer (192-d) SB1 orbit from the 43 Gaia DR4 per-transit RVs, plus the RAVE DR6 epoch as a check.

Times are converted to BTJD (BJD_TDB - 2457000): Gaia obs_time_rv is days from J2010.0 (JD 2455197.5, TCB);
TCB-TDB (~20 s) is ignored. Model: Keplerian + gamma + jitter. Output: rv_post.npz (P, e, K, om, Tp_btjd, gamma, jit).

Usage: python rv_mcmc.py gaia_rv_epochs_local.parquet OUTDIR
"""
import os, sys, json
import numpy as np, pandas as pd, emcee
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebmodel as eb

ep = pd.read_parquet(sys.argv[1]).sort_values('t')
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t = ep.t.values - 1802.5            # BTJD
v, s = ep.rv.values, ep.rv_err.values
# RAVE DR6: 2008-06-23, mid-exposure ~14:40 UT -> JD 2454641.11; HRV -19.98 +- 1.72 km/s (not fitted, used as a check)
T_RAVE, V_RAVE, S_RAVE = 2454641.11 - 2457000, -19.98, 1.72


def lnp(p):
    P, sqecos, sqesin, K, Tp, g, lnj = p
    e = sqecos ** 2 + sqesin ** 2
    if not (150 < P < 250 and e < 0.95 and 0 < K < 100 and -8 < lnj < 2.5):
        return -np.inf
    om = np.degrees(np.arctan2(sqesin, sqecos))
    m = eb.rv(t, P, e, K, om, Tp, g)
    var = s ** 2 + np.exp(2 * lnj)
    return -0.5 * np.sum((v - m) ** 2 / var + np.log(var))


# start from the round-2 solution (Tp converted to BTJD)
x0 = np.array([192.387, np.sqrt(0.704) * np.cos(np.radians(106.6)), np.sqrt(0.704) * np.sin(np.radians(106.6)), 32.82,
               1862.406 - 1802.5, -16.99, -1.0])
nw, nd = 40, 7
rng = np.random.default_rng(42)
p0 = x0 + rng.normal(0, 1, (nw, nd)) * np.array([0.05, 0.01, 0.01, 0.3, 0.2, 0.2, 0.3])
sam = emcee.EnsembleSampler(nw, nd, lnp)
sam.run_mcmc(p0, 12000, progress=False)
ch = sam.get_chain(discard=4000, thin=20, flat=True)
P, c, sn, K, Tp, g, lnj = ch.T
e = c ** 2 + sn ** 2
om = np.degrees(np.arctan2(sn, c)) % 360
# keep Tp near the round-2 epoch (it is periodic; fold into a single window)
Tp = Tp
np.savez(f'{OUT}/rv_post.npz', P=P, e=e, K=K, om=om, Tp=Tp, gamma=g, jit=np.exp(lnj))
q = lambda x: [float(np.percentile(x, 16)), float(np.percentile(x, 50)), float(np.percentile(x, 84))]
fm = 1.0361e-7 * (1 - e ** 2) ** 1.5 * K ** 3 * P
res = dict(n=len(P), acc=float(np.mean(sam.acceptance_fraction)), P=q(P), e=q(e), K=q(K), om=q(om), Tp_btjd=q(Tp), gamma=q(g),
           jitter=q(np.exp(lnj)), fm=q(fm))
# chi2 at the median and RAVE check
pm = [np.median(P), np.median(e), np.median(K), np.median(om), np.median(Tp), np.median(g)]
res['chi2_median'] = float(np.sum(((v - eb.rv(t, *pm)) / s) ** 2))
rv_rave = eb.rv(np.full(len(P), T_RAVE), P, e, K, om, Tp, g)
res['rave_pred'] = q(rv_rave)
res['rave_obs'] = [V_RAVE, S_RAVE]
res['rave_resid_sigma'] = float((V_RAVE - np.median(rv_rave)) / np.hypot(S_RAVE, np.std(rv_rave)))
# phase of the TESS sectors
for name, tt in [('S67', 3138.7), ('S92', 3815.9), ('S94', 3869.0)]:
    ph = ((tt - Tp) / P) % 1
    res[f'phase_{name}'] = q(ph)
print(json.dumps(res, indent=1))
json.dump(res, open(f'{OUT}/rv_post.json', 'w'), indent=1)
