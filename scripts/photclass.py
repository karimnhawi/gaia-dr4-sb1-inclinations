"""Brightness pattern along the spectroscopic orbit for a list of candidates (Gaia DR4 epoch photometry).

For each source: amplitude and phase of the once- and twice-per-orbit terms, and the mean brightness
near the two conjunctions relative to the two quadratures.

theta = true anomaly + omega of the visible star (RV = gamma + K cos theta):
  theta ~ 90  : visible star behind its companion  -> dip here = the companion (or its disc) eclipses the star,
                or the gravity-darkened inner face of a nearly Roche-filling star
  theta ~ 270 : visible star in front              -> dip here, deeper in blue = a luminous companion is eclipsed
  twice-per-orbit term with maxima at theta ~ 0/180 = tidal distortion of the visible star

usage: photclass.py DATA_DIR ids.txt out.csv
"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4
from bhsearch.orbit import kepler_E, J2010_TO_REF_DAYS

D, idfile, out = sys.argv[1:4]
ids = [int(x) for x in open(idfile).read().split()]
orb = pq.read_table(f'{D}/derived_nss_orbits.parquet').to_pandas()
orb = orb[orb.source_id.isin(ids)]
tcol = 'nss_solution_type' if 'nss_solution_type' in orb else 'solution_type'
spec = orb[orb[tcol].isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1', 'AstroSpectroSB1'])].drop_duplicates('source_id').set_index('source_id')
print('sources', len(ids), 'with spectroscopic orbit', len(spec), flush=True)
rows = []
CH = 40
idl = list(spec.index)
for c0 in range(0, len(idl), CH):
    chunk = idl[c0:c0 + CH]
    try:
        t = gdr4.fetch_sources('Photometry/EpochPhotometry', chunk).to_pandas()
    except Exception as e:
        print('fetch failed', c0, str(e)[:100], flush=True); continue
    for sid, r in t.groupby('source_id'):
        sid = int(sid); s = spec.loc[sid]
        P, e, om, T0 = float(s.period), float(s.eccentricity), np.radians(float(s.arg_periastron)), float(s.t_periastron)
        res = dict(source_id=sid, period=P)
        mags = {}
        for band in ('g', 'bp', 'rp'):
            if f'{band}_obs_time' not in r or f'{band}_flux' not in r:
                continue
            tm = pd.to_numeric(r[f'{band}_obs_time'], errors='coerce').to_numpy(float); fl = pd.to_numeric(r[f'{band}_flux'], errors='coerce').to_numpy(float)
            ok = np.isfinite(tm) & np.isfinite(fl) & (fl > 0)
            if ok.sum() < 15:
                continue
            tm = tm[ok] - J2010_TO_REF_DAYS; mag = -2.5 * np.log10(fl[ok]); mag -= np.median(mag)
            keep = np.abs(mag) < 1.5; tm, mag = tm[keep], mag[keep]
            E = kepler_E(2 * np.pi * (tm - T0) / P, e); nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2)); th = nu + om
            Dm = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
            b, *_ = np.linalg.lstsq(Dm, mag, rcond=None); rr = mag - Dm @ b
            thd = np.degrees(th) % 360
            def near(c, w=30):
                m = np.abs(((thd - c + 180) % 360) - 180) < w
                return (float(np.median(mag[m])), int(m.sum())) if m.sum() >= 2 else (np.nan, int(m.sum()))
            q = np.nanmean([near(0)[0], near(180)[0]])
            res.update({f'{band}_n': len(mag), f'{band}_rms': float(np.std(mag)), f'{band}_a1': float(np.hypot(b[1], b[2])), f'{band}_a1_max_theta': float(np.degrees(np.arctan2(-b[2], -b[1])) % 360),
                        f'{band}_a2': float(np.hypot(b[3], b[4])), f'{band}_a2_max_theta': float((np.degrees(np.arctan2(-b[4], -b[3])) / 2) % 180), f'{band}_resid': float(np.std(rr)),
                        f'{band}_dip90': near(90)[0] - q, f'{band}_n90': near(90)[1], f'{band}_dip270': near(270)[0] - q, f'{band}_n270': near(270)[1],
                        f'{band}_coverage': float(len(np.unique((thd // 30).astype(int))) / 12)})
        rows.append(res)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('done', min(c0 + CH, len(idl)), 'of', len(idl), flush=True)
df = pd.DataFrame(rows)
if len(df):
    # tidal: twice-per-orbit term clearly above the scatter, maxima near quadrature
    d = np.abs(((df.g_a2_max_theta + 45) % 90) - 45)
    df['tidal'] = (df.g_a2 > 2.5 * df.g_resid / np.sqrt(df.g_n / 2)) & (d < 25)
    df['eclipse_of_star'] = (df.g_dip90 - df.g_dip270 > np.maximum(0.05, 3 * df.g_resid)) & (df.g_n90 >= 2)
    df['eclipse_of_companion'] = (df.g_dip270 - df.g_dip90 > np.maximum(0.03, 3 * df.g_resid)) & (df.g_n270 >= 2)
    df.to_csv(out, index=False)
    print(df[['source_id', 'period', 'g_n', 'g_rms', 'g_a1', 'g_a2', 'g_a2_max_theta', 'g_resid', 'g_dip90', 'g_n90', 'g_dip270', 'g_n270', 'g_coverage', 'tidal', 'eclipse_of_star', 'eclipse_of_companion']].round(3).to_string(index=False))
