"""Fit orbits to the extracted epoch astrometry, region by region.

For every source: single-star fit and circular-orbit periodogram (cheap triage). A full eccentric
fit runs only when the triage orbit implies a large astrometric mass function. Sources with a
published spectroscopic period also get a fit anchored to that period (linear, always run).
Output: one parquet of per-source results per region. Resumable.
"""
import argparse, glob, os, re, sys, time, warnings
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4, orbit
from bhsearch.orbit import Epochs, YEAR

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('epochs'); ap.add_argument('out')
ap.add_argument('--nss', default='data/derived_nss_orbits.parquet')
ap.add_argument('--workers', type=int, default=10)
ap.add_argument('--fm-trigger', type=float, default=0.15)
ap.add_argument('--regions', default='')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SPEC_TYPES = {'SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1', 'AstroSpectroSB1'}
_nss = None


def nss_spec():
    """Published spectroscopic-type orbits as arrays sorted by source_id."""
    global _nss
    if _nss is None:
        n = pq.read_table(a.nss, columns=['source_id', 'solution_type', 'period', 'eccentricity', 't_periastron', 'arg_periastron',
                                           'semi_amplitude_primary', 'significance', 'rv_n_good_obs_primary']).to_pandas()
        n = n[n.solution_type.isin(SPEC_TYPES) & np.isfinite(n.period) & np.isfinite(n.t_periastron)].copy()
        n['eccentricity'] = n.eccentricity.fillna(0.0)
        n = n.sort_values('source_id').reset_index(drop=True)
        _nss = (n.source_id.values, n)
    return _nss


def spec_rows_for(sid):
    ids, n = nss_spec()
    i0, i1 = np.searchsorted(ids, sid, 'left'), np.searchsorted(ids, sid, 'right')
    return n.iloc[i0:i1] if i1 > i0 else None


def triage(ep):
    """Single-star chi2 and the best circular orbits from the periodogram.

    For each peak: (P, chi2, a0, parallax, parallax_err, ti_stat, fm_lo) where fm_lo is a
    conservative astrometric mass function using parallax + 2 sigma and a0 reduced by its error.
    """
    beta5, chi2_5, _ = orbit.fit_single(ep)
    span = ep.t.max() - ep.t.min()
    periods = 1.0 / np.arange(1.0 / (1.6 * span), 1.0 / 10.0, 0.2 / span)
    pg = orbit.circular_periodogram(ep, periods)
    out = []
    for i in np.argsort(pg):
        if all(abs(np.log(periods[i] / p[0])) > 0.05 for p in out):
            f = orbit.fit_anchored(ep, periods[i], 0.0, 0.0, n_mc=0)
            a_lo = f['a0'] * max(1 - 1.0 / np.sqrt(max(f['ti_stat'], 1e-9)), 0.0)
            plx_hi = f['parallax'] + 2 * f['parallax_err']
            fm_lo = (a_lo / plx_hi) ** 3 / (periods[i] / YEAR) ** 2 if plx_hi > 0 else 0.0
            out.append((periods[i], pg[i], f['a0'], f['parallax'], f['parallax_err'], f['ti_stat'], fm_lo))
        if len(out) >= 3:
            break
    return beta5, chi2_5, out, span


def do_source(sid, ep, spec_rows):
    r = dict(source_id=sid, n=len(ep), g_mag=ep.g_mag, excess_noise=ep.excess_noise, frac_multipeak=ep.frac_multipeak,
             frac_blended=ep.frac_blended, med_sig=float(np.median(ep.sig)))
    beta5, chi2_5, peaks, span = triage(ep)
    p0 = peaks[0]
    red = p0[1] / max(len(ep) - 9, 1)
    dchi2 = (chi2_5 - p0[1]) / max(red, 1.0)
    r.update(span=span, chi2_single=chi2_5, plx_single=beta5[2], circ_P=p0[0], circ_chi2=p0[1], circ_a0=p0[2], circ_plx=p0[3],
             circ_plx_err=p0[4], circ_ti_stat=p0[5], circ_fm_lo=p0[6], circ_fm_lo_max=max(p[6] for p in peaks), circ_dchi2=dchi2,
             circ_var_explained=1 - p0[1] / max(chi2_5, 1e-9))
    r['chi2_scan'] = orbit.scan_angle_chi2(ep)
    # full fit only if a periodic signal explains much of the misfit, clearly beats a scan-angle
    # artefact model, and implies a massive companion
    trigger = ((dchi2 > 60) and (r['circ_var_explained'] > 0.4) and (p0[1] < 0.5 * r['chi2_scan'])
               and (ep.frac_multipeak < 0.1) and any(p[6] > a.fm_trigger and p[5] > 60 for p in peaks))
    if trigger:
        try:
            f = orbit.fit_orbit(ep, n_peaks=2)
            x = f.extra
            r.update(P=f.P, e=f.e, T0=f.T0, a0=f.a0, inc=np.degrees(f.inc), omega=np.degrees(f.omega), Omega=np.degrees(f.Omega),
                     plx=f.parallax, pmra=f.lin[3], pmdec=f.lin[4], chi2=f.chi2, jitter=f.jitter, fm=f.mass_function,
                     chi2_single_scaled=x.get('chi2_single_scaled', np.nan), chi2_scan_scaled=orbit.scan_angle_chi2(ep, np.sqrt(ep.sig**2 + f.jitter**2)), a0_err=x.get('a0_err', np.nan), P_err=x.get('P_err', np.nan),
                     plx_err=x.get('plx_err', np.nan), fm_p16=x.get('fm_p16', np.nan), fm_p50=x.get('fm_p50', np.nan), fm_p84=x.get('fm_p84', np.nan))
        except Exception as ex:
            r['fit_error'] = repr(ex)[:200]
    rows = [r]
    anchored = []
    if spec_rows is not None:
        for _, s in spec_rows.iterrows():
            if not (0 <= s.eccentricity < 0.99) or s.period <= 0:
                continue
            try:
                f = orbit.fit_anchored(ep, s.period, s.eccentricity, s.t_periastron)
            except Exception:
                continue
            a1sini = 9.1913e-5 * s.semi_amplitude_primary * s.period * np.sqrt(1 - s.eccentricity**2)
            with np.errstate(all='ignore'):
                ratio = f['a0_samples'] * f['sin_i_samples'] / (np.maximum(f['parallax_samples'], 1e-6) * a1sini)
            anchored.append(dict(source_id=sid, solution_type=s.solution_type, period=s.period, eccentricity=s.eccentricity,
                                 K1=s.semi_amplitude_primary, spec_significance=s.significance, n=f['n'], g_mag=ep.g_mag,
                                 chi2_single=f['chi2_single'], chi2_orbit=f['chi2_orbit'], dchi2=f['dchi2'], ti_stat=f['ti_stat'],
                                 plx=f['parallax'], plx_err=f['parallax_err'], a0=f['a0'], a0_p16=f['a0_p16'], a0_p84=f['a0_p84'],
                                 inc=f['inc'], inc_p16=f['inc_p16'], inc_p84=f['inc_p84'], omega_astro=f['omega'], omega_spec=s.arg_periastron,
                                 a1sini_au=a1sini, ratio=float(np.nanmedian(ratio)), ratio_p16=float(np.nanpercentile(ratio, 16)),
                                 ratio_p84=float(np.nanpercentile(ratio, 84)), sini_p16=float(np.percentile(f['sin_i_samples'], 16)),
                                 sini_p50=float(np.percentile(f['sin_i_samples'], 50)), sini_p84=float(np.percentile(f['sin_i_samples'], 84)),
                                 excess_noise=ep.excess_noise, frac_multipeak=ep.frac_multipeak))
    return rows, anchored


def do_region(args):
    region, files = args
    outp = os.path.join(a.out, f'fit_{region}.parquet')
    if os.path.exists(outp):
        return region, 0, 0, 0.0
    t0 = time.time()
    t = pa.concat_tables([pq.read_table(f) for f in files]).to_pandas()
    rows, anch = [], []
    for sid, g in t.groupby('source_id', sort=False):
        if len(g) < 25:
            continue
        g = g.sort_values('t')
        ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values,
                    g_mag=float(np.nanmedian(g.g_mag.values)), n_transits_raw=len(g))
        ep.excess_noise = float(g.excess_noise.values[0]); ep.frac_multipeak = float(g.multipeak.mean()); ep.frac_blended = float(g.blended.mean())
        try:
            r, an = do_source(int(sid), ep, spec_rows_for(int(sid)))
        except Exception as ex:
            r, an = [dict(source_id=int(sid), n=len(ep), fit_error=repr(ex)[:200])], []
        rows += r; anch += an
    pd.DataFrame(rows).to_parquet(outp + '.tmp'); os.replace(outp + '.tmp', outp)
    if anch:
        pd.DataFrame(anch).to_parquet(os.path.join(a.out, f'anch_{region}.parquet'))
    return region, len(rows), len(anch), time.time() - t0


if __name__ == '__main__':
    expected = {r: [k.split('/')[-1] for k, _ in v] for r, v in gdr4.listing(gdr4.EPOCH_ASTROMETRY).items()}
    have = set(os.listdir(a.epochs))
    jobs = []
    for region, names in sorted(expected.items()):
        if a.regions and not re.match(a.regions, region):
            continue
        if all((n in have) or (n + '.empty' in have) for n in names):
            files = [os.path.join(a.epochs, n) for n in names if n in have]
            if files and not os.path.exists(os.path.join(a.out, f'fit_{region}.parquet')):
                jobs.append((region, files))
    print(len(jobs), 'complete regions to fit', flush=True)
    nss_spec()
    t0 = time.time(); ns = 0
    with Pool(a.workers) as pool:
        for region, n, na, dt in pool.imap_unordered(do_region, jobs):
            ns += n
            print(f'{region}: {n} sources, {na} anchored, {dt:.0f}s | total {ns} in {(time.time()-t0)/60:.1f} min', flush=True)
    print('DONE', flush=True)
