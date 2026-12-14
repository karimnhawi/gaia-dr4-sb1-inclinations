#!/usr/bin/env python
"""Download every TESS product for TIC 209218292 (Gaia DR4 6750320663707295104).

- SPOC 2-min light curve + target pixel file (sector 67)
- TESS-SPOC / QLP FFI light curves (sectors 67, 92, 94)
- TESScut FFI cutouts (21x21 px) for every sector that covers the star (27, 67, 92, 94)
- list of SPOC data-validation (TCE) products, if any

Usage: uv run --with lightkurve python get_tess.py OUTDIR
"""
import os, sys, json, warnings
import numpy as np
import lightkurve as lk
from astroquery.mast import Observations

warnings.filterwarnings('ignore')
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
TIC = 'TIC 209218292'
log = {}

sr = lk.search_lightcurve(TIC)
print(sr, flush=True)
log['lightcurves'] = []
for i in range(len(sr)):
    a, m, e = sr.author[i], sr.mission[i], float(sr.exptime[i].value)
    if a not in ('SPOC', 'TESS-SPOC', 'QLP'):
        continue
    try:
        lc = sr[i].download(download_dir=OUT, quality_bitmask='none')
        log['lightcurves'].append(dict(author=a, mission=m, exptime=e, file=lc.meta.get('FILENAME', '')))
        print('LC', a, m, e, len(lc), flush=True)
    except Exception as ex:
        print('LC fail', a, m, ex)

st = lk.search_targetpixelfile(TIC)
print(st, flush=True)
log['tpf'] = []
for i in range(len(st)):
    if st.author[i] != 'SPOC':
        continue
    try:
        tp = st[i].download(download_dir=OUT, quality_bitmask='none')
        log['tpf'].append(dict(mission=st.mission[i], exptime=float(st.exptime[i].value), shape=list(tp.flux.shape)))
        print('TPF', st.mission[i], tp.flux.shape, flush=True)
    except Exception as ex:
        print('TPF fail', ex)

sc = lk.search_tesscut(TIC)
print(sc, flush=True)
log['tesscut'] = []
for i in range(len(sc)):
    try:
        tp = sc[i].download(cutout_size=21, download_dir=OUT, quality_bitmask='none')
        log['tesscut'].append(dict(mission=sc.mission[i], shape=list(tp.flux.shape), file=tp.path))
        print('CUT', sc.mission[i], tp.flux.shape, tp.path, flush=True)
    except Exception as ex:
        print('CUT fail', sc.mission[i], ex)

# SPOC data-validation products (TCEs)
try:
    obs = Observations.query_criteria(target_name='209218292', obs_collection='TESS')
    print(obs['obs_id', 'dataproduct_type', 't_exptime'], flush=True)
    prods = Observations.get_product_list(obs)
    dv = prods[[('dv' in str(d).lower()) or ('DVR' in str(s)) or ('DVT' in str(s)) or ('DVS' in str(s))
                for d, s in zip(prods['description'], prods['productSubGroupDescription'])]]
    print('DV products:', len(dv))
    for r in dv:
        print('  ', r['productFilename'], r['description'])
    log['dv'] = [str(r['productFilename']) for r in dv]
    if len(dv):
        Observations.download_products(dv, download_dir=OUT)
except Exception as ex:
    print('DV query fail', ex)

json.dump(log, open(os.path.join(OUT, 'get_tess.json'), 'w'), indent=1, default=str)
print('done')
