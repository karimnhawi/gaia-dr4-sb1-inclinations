"""List the bright Be stars of SIMBAD (object type Be*, G = 8-10) with their Gaia DR3 identifiers and the
region of the DR4 epoch-astrometry repository that holds each. Writes data/grb/be/simbad_be.csv."""
import io as _io, os, sys, urllib.parse, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{D}/cache')
sys.path.insert(0, ROOT)
import pandas as pd
from bhsearch import gdr4
adql = ("SELECT b.main_id, b.ra, b.dec, b.otype, b.sp_type, f.flux AS g, i.id AS gaia FROM basic AS b JOIN flux AS f ON f.oidref=b.oid "
        "JOIN ident AS i ON i.oidref=b.oid WHERE b.otype='Be*' AND f.filter='G' AND f.flux BETWEEN 8.0 AND 10.0 AND i.id LIKE 'Gaia DR3 %'")
data = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql)).encode()
with urllib.request.urlopen('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync', data=data, timeout=180) as r:
    be = pd.read_csv(_io.BytesIO(r.read()))
be['source_id'] = be.gaia.str.replace('Gaia DR3 ', '').astype('int64')
be = be.drop_duplicates('source_id')
lst = gdr4.listing(gdr4.EPOCH_ASTROMETRY)
be['region'] = [gdr4.region_of(s, lst) for s in be.source_id]
os.makedirs(f'{D}/be', exist_ok=True)
be.to_csv(f'{D}/be/simbad_be.csv', index=False)
print(len(be), 'Be stars in', be.region.nunique(), 'regions')
