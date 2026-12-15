"""Be-star control for HESS J0632+057: does the search that finds the 317.3 d signal fire on other Be stars?

Runs the fixed search of vet.py (circular orbit at 317.3 d, grid over e and phase, period scan,
whole-range periodogram) on every bright star in data/grb/be/groups, and compares the SIMBAD Be stars
with the other bright stars of the same row groups (same fields, same scanning law).
"""
import glob, io as _io, os, sys, urllib.parse, urllib.request, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/grb')
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, ks_2samp
from bhsearch import io, orbit
import vet
warnings.filterwarnings('ignore')
SID = vet.SID


def tap(adql):
    data = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql)).encode()
    with urllib.request.urlopen('https://gea.esac.esa.int/tap-server/tap/sync', data=data, timeout=300) as r:
        return pd.read_csv(_io.BytesIO(r.read()))


def gaia_meta(ids):
    path = f'{D}/be/gaia.csv'
    if os.path.exists(path):
        g = pd.read_csv(path).set_index('source_id')
        if set(ids) <= set(g.index): return g
    parts = []
    for k in range(0, len(ids), 400):
        lst = ','.join(map(str, ids[k:k + 400]))
        g = tap(f'SELECT source_id, ra, dec, l, b, ecl_lat, parallax, phot_g_mean_mag, bp_rp, ruwe FROM gaiadr4.gaia_source WHERE source_id IN ({lst})').set_index('source_id')
        g['nss'] = 0
        for t in ('nss_two_body_orbit', 'nss_acceleration_astro', 'nss_non_linear_spectro', 'rvs_two_body_orbit'):
            h = tap(f'SELECT source_id FROM gaiadr4.{t} WHERE source_id IN ({lst})')
            g.loc[g.index.intersection(h.source_id), 'nss'] += 1
        parts.append(g)
    g = pd.concat(parts); g.to_csv(path)
    return g


def peak(ep, periods):
    """Highest scaled gain of a circular orbit anywhere in 60-1500 d, away from one year."""
    _, c5, _ = orbit.fit_single(ep)
    c9 = orbit.circular_periodogram(ep, periods)
    s = (c5 - c9) / np.maximum(c9 / (len(ep) - 9), 1.0)
    s[np.abs(periods - 365.25) < 25] = np.nan
    j = np.nanargmax(s)
    return s[j], periods[j]


if __name__ == '__main__':
    target = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    span = target.t.max() - target.t.min()
    periods = 1.0 / np.arange(1.0 / 1500, 1.0 / 60, 0.1 / span)
    files = sorted(glob.glob(f'{D}/be/groups/*.parquet'))
    eps = io.epochs_by_source(pa.concat_tables([pq.read_table(f) for f in files], promote_options='default'))
    be = pd.read_csv(f'{D}/be/simbad_be.csv').drop_duplicates('source_id').set_index('source_id')
    n_be_any = len(set(eps) & set(be.index))
    eps = {s: e for s, e in eps.items() if len(e) >= 60 and 8.0 <= e.g_mag <= 10.0}
    meta = gaia_meta(sorted(eps))
    rows = []
    for sid, ep in eps.items():
        _, c5, _ = orbit.fit_single(ep)
        c, (ps, pp), (pk, pkp) = vet.circ(ep), vet.pscan(ep), peak(ep, periods)
        r = dict(source_id=sid, is_be=sid in be.index, n=len(ep), g=ep.g_mag, sig=np.median(ep.sig) * 1e3, chi2dof=c5 / (len(ep) - 5),
                 d_circ=c['d'], a0_circ=c['a0'], d_scan=ps, p_scan=pp, d_peak=pk, p_peak=pkp, d_grid=np.nan)
        if r['is_be']: r['d_grid'] = vet.grid(ep)['d']
        rows.append(r)
    r = pd.DataFrame(rows).set_index('source_id').join(meta).join(be[['main_id', 'sp_type']])
    r.to_csv(f'{D}/be/results.csv')
    c, g, (ps, pp), (pk, pkp) = vet.circ(target), vet.grid(target), vet.pscan(target), peak(target, periods)
    print(f'{len(files)} row groups; Be stars with any epochs {n_be_any}; stars with >= 60 transits and G 8-10: {len(r)} ({int(r.is_be.sum())} Be)')
    print(f'target: circular {c["d"]:.1f} (a0 {c["a0"]:.0f} uas), grid {g["d"]:.1f}, scan 290-345 d {ps:.1f}, whole-range peak {pk:.1f} at {pkp:.0f} d')
    clean = (r.ruwe < 1.2) & (r.nss == 0)
    sets = [('Be stars, all', r.is_be), ('Be stars, no DR4 binary solution', r.is_be & (r.nss == 0)), ('Be stars, RUWE < 1.2 and no binary solution', r.is_be & clean),
            ('other bright stars in the same fields, RUWE < 1.2 and no binary solution', ~r.is_be & clean)]
    for lab, m in sets:
        q = r[m]
        print(f'[{lab}: {len(q)}]  RUWE 16/50/84: ' + ' / '.join(f'{x:.2f}' for x in np.nanpercentile(q.ruwe, [16, 50, 84])) + f'; single-star chi2/dof: ' + ' / '.join(f'{x:.1f}' for x in np.percentile(q.chi2dof, [16, 50, 84])))
        print(f'   circular at 317.3 d: 50/90 pct {vet.pct(q.d_circ, (50, 90))}, max {q.d_circ.max():.1f}; >= target {c["d"]:.1f}: {int((q.d_circ >= c["d"]).sum())}')
        if q.d_grid.notna().any(): print(f'   grid over e, phase:  50/90 pct {vet.pct(q.d_grid, (50, 90))}, max {q.d_grid.max():.1f}; >= target {g["d"]:.1f}: {int((q.d_grid >= g["d"]).sum())}')
        print(f'   scan 290-345 d:      50/90 pct {vet.pct(q.d_scan, (50, 90))}, max {q.d_scan.max():.1f}; >= target {ps:.1f}: {int((q.d_scan >= ps).sum())}')
        print(f'   peak anywhere 60-1500 d: 50/90 pct {vet.pct(q.d_peak, (50, 90))}, max {q.d_peak.max():.1f}; >= target {pk:.1f}: {int((q.d_peak >= pk).sum())}')
        print(f'   a0 of the circular fit 16/50/84: {vet.pct(q.a0_circ)} uas; >= target {c["a0"]:.0f}: {int((q.a0_circ >= c["a0"]).sum())}')
    a, b = r[r.is_be & clean], r[~r.is_be & clean]
    for col in ('d_circ', 'd_peak', 'a0_circ', 'chi2dof'):
        if len(a) > 3 and len(b) > 3:
            print(f'Be vs other (both RUWE < 1.2, no binary solution), {col}: medians {a[col].median():.2f} vs {b[col].median():.2f}; Mann-Whitney p {mannwhitneyu(a[col], b[col]).pvalue:.3f}; KS p {ks_2samp(a[col], b[col]).pvalue:.3f}')
    cols = ['main_id', 'sp_type', 'n', 'g', 'ruwe', 'nss', 'ecl_lat', 'chi2dof', 'd_circ', 'a0_circ', 'd_grid', 'd_scan', 'd_peak', 'p_peak']
    print(r[r.is_be].sort_values('d_circ', ascending=False).head(12)[cols].round(2).to_string())
