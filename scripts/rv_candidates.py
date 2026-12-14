"""Rank RV-only orbits (rv_orbits.py) for massive unseen companions and test the best against the
epoch astrometry with the RV period, eccentricity and periastron time held fixed.

Usage: rv_candidates.py DATA orbits.parquet OUT_PREFIX [--m2 1.0] [--workers 8]
Writes OUT_PREFIX_good.parquet (orbits passing the RV quality cuts, with source properties) and
OUT_PREFIX_cand.csv (massive-companion candidates with the astrometric test).
"""
import argparse, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.dataset as ds, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4, io, orbit
from bhsearch.orbit import Epochs, J2010_TO_REF_DAYS

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('orbits'); ap.add_argument('out')
ap.add_argument('--m2', type=float, default=1.0)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
D = a.data
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)

_MG = np.array([-1.0, -0.5, 0.2, 0.8, 1.6, 2.5, 3.1, 3.8, 4.2, 4.67, 5.4, 5.9, 6.6, 7.6, 8.6, 9.3, 11.7])
_MS = np.array([5.0, 4.0, 3.0, 2.5, 2.0, 1.6, 1.4, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2])


def rough_m1(abs_g0, bp_rp0, logg):
    ms = np.interp(abs_g0, _MG, _MS)
    ms_mg_at_colour = np.interp(bp_rp0, [0.0, 0.4, 0.8, 1.0, 1.4, 1.9, 2.5], [1.2, 2.8, 4.9, 5.8, 7.2, 8.7, 10.5])
    giant = (abs_g0 < ms_mg_at_colour - 1.5) | (np.nan_to_num(logg, nan=4.5) < 3.6)
    return np.where(giant, 1.2, ms), giant


def m2_min_of(fm, m1):
    """Smallest companion mass for mass function fm and primary mass m1 (edge-on)."""
    m2 = np.full_like(fm, np.nan, dtype=float)
    for i, (f, m) in enumerate(zip(fm, m1)):
        if not (np.isfinite(f) and np.isfinite(m) and f > 0):
            continue
        lo, hi = 1e-4, 1e4
        for _ in range(100):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if mid**3 / (m + mid) ** 2 < f else (lo, mid)
        m2[i] = np.sqrt(lo * hi)
    return m2


o = pd.read_parquet(a.orbits)
o = o[o.error.isna()] if 'error' in o else o
o['var_robust'] = o.chi2_const_drop1 / np.maximum(o.n - 2, 1)
o['alias_dchi2'] = (o.chi2_alt - o.chi2).fillna(1e9)
good = o[(o.n >= 12) & (o.chi2_red < 5) & (o.var_robust > 20) & (o.K > 5 * o.err_med) & (o.phase_cov > 0.5) & (o.e < 0.85)
         & ((o.alias_dchi2 > np.maximum(25, 0.5 * o.chi2)) | (np.abs(np.log(o.fm_alt / o.fm)) < 0.3)) & (o.frac_sb2 < 0.2)].copy()
print('orbits fitted', len(o), '| pass RV quality', len(good), flush=True)

cols = ['source_id', 'ra', 'dec', 'l', 'b', 'parallax', 'parallax_error', 'tentative_parallax_bias', 'ruwe', 'ipd_frac_multi_peak',
        'phot_g_mean_mag', 'bp_rp', 'teff', 'logg', 'mh', 'ag', 'ebpminrp', 'vbroad', 'fraction_double_lined', 'rv_amplitude_robust' if False else 'radial_velocity',
        'phot_variable_flag', 'phot_variable_best_class', 'grvs_mag']
have = set(ds.dataset(f'{D}/derived_sources_rv.parquet').schema.names)
src = ds.dataset(f'{D}/derived_sources_rv.parquet').to_table(columns=[c for c in cols if c in have], filter=ds.field('source_id').isin(good.source_id.values)).to_pandas()
good = good.merge(src, on='source_id', how='left')
known = pd.read_csv(f'{D}/known_candidates.csv')
kn = known.groupby('source_id').catalogue.agg(lambda x: '|'.join(sorted(set(x)))).rename('known_cats')
nss = pq.read_table(f'{D}/derived_nss_orbits.parquet', columns=['source_id', 'solution_type']).to_pandas()
good = good.join(kn, on='source_id').join(nss.groupby('source_id').solution_type.agg(lambda x: '|'.join(sorted(set(x)))).rename('nss_types'), on='source_id')
good['known_cats'] = good.known_cats.fillna(''); good['nss_types'] = good.nss_types.fillna('')
rvs2b = ds.dataset(f'{D}/Spectroscopy/RvsTwoBodyOrbit', format='parquet').to_table(columns=['source_id']).column(0).to_numpy()
good['in_rvs_two_body'] = good.source_id.isin(rvs2b)
plx = good.parallax - good.tentative_parallax_bias.fillna(-0.02)
good['plx_corr'] = plx; good['plx_snr'] = plx / good.parallax_error
dist = 1000 / plx.clip(lower=0.02)
good['abs_g0'] = good.phot_g_mean_mag - 5 * np.log10(dist) + 5 - good.ag.fillna(0)
good['bp_rp0'] = good.bp_rp - good.ebpminrp.fillna(0)
good['m1'], good['giant'] = rough_m1(good.abs_g0.values, good.bp_rp0.fillna(0.8).values, good.logg.values)
good['m2_min'] = m2_min_of(good.fm.values, good.m1.values)
good['a1sini_au'] = 9.1913e-5 * good.K * good.P * np.sqrt(1 - good.e**2)
good.to_parquet(f'{a.out}_good.parquet')
print(good.phot_variable_best_class.value_counts().head(12).to_string())

cand = good[(good.m2_min > a.m2) & (good.plx_snr > 5)].sort_values('m2_min', ascending=False).copy()
print('massive-companion candidates (m2_min >', a.m2, '):', len(cand), '| giants:', int(cand.giant.sum()), '| in known lists:', int((cand.known_cats != '').sum()), flush=True)

LST = gdr4.listing(gdr4.EPOCH_ASTROMETRY)


def local_epochs(sid):
    names = [k.split('/')[-1] for k, _ in LST.get(gdr4.region_of(sid, LST), [])]
    parts = []
    for n in names:
        for sub in ('epochs_astro', 'epochs_astro_extra'):
            p = f'{D}/{sub}/{n}'
            if os.path.exists(p):
                t = pq.read_table(p, filters=[('source_id', '=', sid)])
                if t.num_rows:
                    parts.append(t); break
    if not parts:
        # not extracted earlier: read just this source's row groups from the CDN
        try:
            t = gdr4.fetch_sources(gdr4.EPOCH_ASTROMETRY, [sid], columns=io.ASTRO_COLUMNS)
            ep = io.epochs_by_source(t).get(sid) if t is not None and t.num_rows else None
        except Exception:
            ep = None
        if ep is not None and not hasattr(ep, 'frac_multipeak'):
            ep.frac_multipeak = np.nan
        return ep
    g = pa.concat_tables(parts).to_pandas().sort_values('t')
    ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values,
                g_mag=float(np.nanmedian(g.g_mag)))
    ep.frac_multipeak = float(g.multipeak.mean())
    return ep


def astro_test(row):
    sid, P, e, T0 = int(row['source_id']), row['P'], row['e'], row['T0'] - J2010_TO_REF_DAYS
    r = dict(source_id=sid)
    try:
        ep = local_epochs(sid)
    except Exception as ex:
        r['astro_error'] = repr(ex)[:100]; return r
    if ep is None or len(ep.t) < 20:
        r['n_astro'] = 0 if ep is None else len(ep.t); return r
    f = orbit.fit_anchored(ep, P, e, T0, n_mc=1000)
    rng = np.random.default_rng(3); null = []
    for _ in range(200):
        Pr = P * np.exp(rng.uniform(-0.7, 0.7))
        if abs(np.log(Pr / P)) > 0.06:
            null.append(orbit.fit_anchored(ep, Pr, e, rng.uniform(0, Pr), n_mc=0)['ti_stat'])
    null = np.array(null)
    plx_c = row['plx_corr']
    with np.errstate(all='ignore'):
        ratio = f['a0_samples'] * f['sin_i_samples'] / (np.maximum(f['parallax_samples'] - (row['parallax'] - plx_c), 1e-6) * row['a1sini_au'])
    s3 = np.clip(f['sin_i_samples'], 1e-3, 1) ** 3
    r.update(n_astro=len(ep.t), frac_multipeak=ep.frac_multipeak, ti_stat=f['ti_stat'], null_p99=float(np.percentile(null, 99)), null_frac=float((null >= f['ti_stat']).mean()),
             a0=f['a0'], inc=f['inc'], inc_p16=f['inc_p16'], inc_p84=f['inc_p84'], plx_astro=f['parallax'],
             ratio=float(np.nanmedian(ratio)), ratio_p16=float(np.nanpercentile(ratio, 16)), ratio_p84=float(np.nanpercentile(ratio, 84)),
             m2_floor=float(np.nanpercentile(row['fm'] / s3, 50)), m2_floor_p16=float(np.nanpercentile(row['fm'] / s3, 16)),
             sini_p50=float(np.median(f['sin_i_samples'])))
    return r


YR = 365.25
cand['period_alias'] = (np.abs(np.log(cand.P / YR)) < 0.1) | (np.abs(np.log(cand.P / (YR / 2))) < 0.05)
cand['pulsator'] = cand.phot_variable_best_class.fillna('').str.contains('LPV|CEP|RR|DSCT|MIRA|SR')
cand['test_astro'] = ~cand.period_alias & ~cand.pulsator & (cand.phot_g_mean_mag < 16)
print('astrometric test on', int(cand.test_astro.sum()), 'of', len(cand), '(others: 1-yr/half-yr period alias, pulsator, or G>16)', flush=True)
if cand.test_astro.any():
    with Pool(a.workers) as pool:
        at = pd.DataFrame(pool.map(astro_test, [r for _, r in cand[cand.test_astro].iterrows()]))
    cand = cand.merge(at, on='source_id', how='left')
cand.to_csv(f'{a.out}_cand.csv', index=False)
show = ['source_id', 'phot_g_mean_mag', 'n', 'P', 'e', 'K', 'fm', 'chi2_red', 'var_robust', 'alias_dchi2', 'P_alt', 'm1', 'giant', 'm2_min', 'plx_corr', 'abs_g0', 'bp_rp0',
        'phot_variable_best_class', 'vbroad', 'ruwe', 'n_astro', 'ti_stat', 'null_p99', 'inc', 'ratio', 'ratio_p16', 'ratio_p84', 'm2_floor', 'known_cats', 'nss_types']
print(cand[[c for c in show if c in cand]].head(150).round(3).to_string(index=False))
