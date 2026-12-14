"""Fetch broadband photometry (2MASS, AllWISE, APASS, Pan-STARRS) and Bayestar extinction for one position."""
import sys, json, requests, io
from astropy.io.votable import parse_single_table
ra, dec = float(sys.argv[1]), float(sys.argv[2])
CATS = {'2MASS': 'II/246/out', 'AllWISE': 'II/328/allwise', 'APASS9': 'II/336/apass9', 'PS1': 'II/349/ps1', 'TESS-TIC': 'IV/39/tic82', 'LAMOST': 'V/164/dr7', 'StarHorse': 'I/354/starhorse'}
for host in ('vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr'):
    ok = False
    for name, cat in CATS.items():
        try:
            r = requests.get(f'https://{host}/viz-bin/votable', params={'-source': cat, '-c': f'{ra} {dec}', '-c.rs': '3', '-out.max': '3', '-out.all': '1'}, timeout=60)
            t = parse_single_table(io.BytesIO(r.content)).to_table()
            ok = True
            for row in t:
                print(name, {c: (row[c].item() if hasattr(row[c], 'item') else str(row[c])) for c in t.colnames if not str(row[c]) in ('--', '', 'nan')})
        except Exception as e:
            print(name, 'none/failed:', str(e)[:80])
    if ok: break
try:
    from astropy.coordinates import SkyCoord; import astropy.units as u
    g = SkyCoord(ra * u.deg, dec * u.deg).galactic
    r = requests.post('http://argonaut.skymaps.info/api/v2/bayestar2019/query', json={'l': g.l.deg, 'b': g.b.deg, 'mode': 'median'}, timeout=60).json()
    import numpy as np
    dm = np.arange(4, 19.01, 0.125); d = 10 ** (dm / 5 + 1)
    for dd, e in zip(d, r['samples'] if 'samples' in r else r['median']):
        if 1500 < dd < 6000: print(f'Bayestar19 d={dd:.0f} pc E={e:.3f}')
    print('converged', r.get('converged'))
except Exception as e:
    print('bayestar failed', str(e)[:200])
