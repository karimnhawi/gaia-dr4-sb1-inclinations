"""Gaia DR4 catalogue values and binary-table membership for the comparison stars."""
import glob, io as _io, urllib.parse, urllib.request
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ids = sorted(set(pa.concat_tables([pq.read_table(f, columns=['source_id']) for f in glob.glob(f'{D}/groups/*.parquet')])['source_id'].to_pylist()))
def q(adql):
    data = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql)).encode()
    with urllib.request.urlopen('https://gea.esac.esa.int/tap-server/tap/sync', data=data, timeout=180) as r:
        return pd.read_csv(_io.BytesIO(r.read()))
lst = ','.join(map(str, ids))
g = q(f'SELECT source_id, ra, dec, parallax, parallax_error, phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise FROM gaiadr4.gaia_source WHERE source_id IN ({lst})').set_index('source_id')
g['nss'] = 0
for t in ('nss_two_body_orbit', 'nss_acceleration_astro', 'nss_non_linear_spectro', 'rvs_two_body_orbit'):
    try:
        h = q(f'SELECT source_id FROM gaiadr4.{t} WHERE source_id IN ({lst})')
        g.loc[g.index.intersection(h.source_id), 'nss'] += 1
        print(t, len(h))
    except Exception as e:
        print(t, 'failed', repr(e)[:120])
g.to_csv(f'{D}/comparison_gaia.csv')
print(len(ids), 'ids ->', len(g), 'rows; in a binary table:', int((g.nss > 0).sum()))
