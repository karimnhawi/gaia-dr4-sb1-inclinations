#!/usr/bin/env python
"""Gaia DR4 checks: variability tables for the source, and its G epoch photometry phased at the TESS ephemeris.
Usage: python gaia_checks.py EPOCHPHOT.pkl OUTDIR"""
import sys, os, json, pickle
sys.path.insert(0, os.environ.get('BHSEARCH_ROOT', '.'))  # folder that contains bhsearch/
import numpy as np
from bhsearch import gdr4
SID = 6750320663707295104
OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
res = {}
for prod in ['Variability/VariSummary', 'Variability/VariEclipsingBinary', 'Variability/VariClassifierResult',
             'Spectroscopy/RvsEpochParametersDouble']:
    try:
        t = gdr4.fetch_sources(prod, [SID]).to_pandas()
        res[prod] = t.iloc[0].astype(str).to_dict() if len(t) else 'no row'
        print(prod, len(t), flush=True)
        if len(t): print(t.T.to_string()[:3000])
    except Exception as ex:
        res[prod] = f'error: {ex}'[:300]; print(prod, 'error', ex)
# epoch photometry of the target, phased at the TESS ephemeris (mean P_in from the linear part of the N-body fit)
d = pickle.load(open(sys.argv[1], 'rb'))
d = d[d.source_id == SID]
tt = np.concatenate([np.atleast_1d(x) for x in d.g_obs_time.values]).astype(float)
ff = np.concatenate([np.atleast_1d(x) for x in d.g_flux.values]).astype(float)
ee = np.concatenate([np.atleast_1d(x) for x in d.g_flux_error.values]).astype(float)
m = np.isfinite(tt) & np.isfinite(ff) & (ff > 0)
tt, ff, ee = tt[m], ff[m], ee[m]
# Gaia epoch photometry times: days from J2010.0 (BJD TCB) -> BTJD
tb = tt - 1802.5
f = ff / np.median(ff); e = ee / np.median(ff)
P_IN, T0 = float(sys.argv[3]), float(sys.argv[4])
ph = ((tb - T0) / (P_IN / 2)) % 1
ph[ph > 0.5] -= 1
dt = ph * P_IN / 2
ins = np.abs(dt) < 0.02
res['epochphot'] = dict(n=int(len(f)), rms_ppt=float(np.std(f) * 1e3), med_err_ppt=float(np.median(e) * 1e3), n_in_eclipse_core=int(ins.sum()),
                        mean_in_ppt=float((np.mean(f[ins]) - np.mean(f[~ins])) * 1e3) if ins.sum() else None,
                        err_in_ppt=float(np.std(f[~ins]) / np.sqrt(max(ins.sum(), 1)) * 1e3),
                        expected_depth_G_ppt='~1.6 (pair light ~1.3% in G vs 2.2% in TESS, central eclipse depth 2.6 ppt in TESS)',
                        t_span_btjd=[float(tb.min()), float(tb.max())])
print(json.dumps(res['epochphot'], indent=1))
np.savez(f'{OUT}/gaia_epochphot_target.npz', t=tb, f=f, e=e)
json.dump(res, open(f'{OUT}/gaia_checks.json', 'w'), indent=1, default=str)
