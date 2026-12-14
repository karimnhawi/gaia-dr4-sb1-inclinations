#!/usr/bin/env python
"""Collect the Gaia DR4 data for 6750320663707295104: per-transit RVs (single + double), RvsTwoBodyOrbit row,
round-2 RV fit, GaiaSource row. Writes data/gaia_*.parquet / json."""
import sys, os, json, glob
sys.path.insert(0, os.environ.get('BHSEARCH_ROOT', '.'))  # folder that contains bhsearch/
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.dataset as ds
from bhsearch import gdr4
SID = 6750320663707295104
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
D = os.environ.get('BH_DATA', 'data')  # local copy of the Gaia DR4 tables

def grab_local(pattern, name):
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        print('no files', pattern); return None
    t = ds.dataset(files, format='parquet').to_table(filter=ds.field('source_id') == SID).to_pandas()
    print(name, len(t)); t.to_parquet(f'{OUT}/gaia_{name}.parquet'); return t

ep = grab_local(f'{D}/rvs_all/epochs/*.parquet', 'rv_epochs_local')
orb = grab_local(f'{D}/Spectroscopy/RvsTwoBodyOrbit/**/*.parquet', 'rvs_two_body_orbit')
if orb is not None and len(orb):
    print(orb.T.to_string())
for f in ('rv_orbits_all.parquet',):
    t = pd.read_parquet(f'{D}/{f}', filters=[('source_id', '==', SID)])
    print(f, len(t)); print(t.T.to_string()); t.to_parquet(f'{OUT}/gaia_round2_rvfit.parquet')
for prod in ('Spectroscopy/RvsEpochParametersSingle', 'Spectroscopy/RvsEpochParametersDouble'):
    try:
        t = gdr4.fetch_sources(prod, [SID]).to_pandas()
        print(prod, len(t), list(t.columns))
        t.to_parquet(f'{OUT}/gaia_{prod.split("/")[1]}.parquet')
    except Exception as ex:
        print('fail', prod, ex)
try:
    t = grab_local(f'{D}/GaiaSourceWithRv/data/*.parquet', 'source')
    if t is not None: print(t.T.to_string()[:6000])
except Exception as ex:
    print('source fail', ex)
