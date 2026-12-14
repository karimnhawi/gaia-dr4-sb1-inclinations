"""Fit Keplerian orbits to DR4 epoch RVs of strongly RV-variable stars (output of stream_rvs.py).

Per source: circular periodogram (floating mean) on a dense frequency grid, then for the best few
peaks a grid over (e, T0) with the linear parameters (offset, K cos w, K sin w) solved exactly,
polished by least squares. Records the best orbit, the best orbit at a clearly different period
(alias test), the chi2 of a constant model, and the spectroscopic mass function.
Usage: rv_orbits.py RVS_DIR OUT.parquet [--workers N] [--min-n 10] [--min-ptp 40] [--min-chi2 25]
"""
import argparse, glob, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq
from scipy.optimize import least_squares
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch.orbit import kepler_E  # safeguarded solver (local copy failed at e > 0.95)

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('rvs'); ap.add_argument('out')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--min-n', type=int, default=10)
ap.add_argument('--min-ptp', type=float, default=40.0)
ap.add_argument('--min-chi2', type=float, default=25.0)
ap.add_argument('--nss', default='data/derived_nss_orbits.parquet')
ap.add_argument('--floor', type=float, default=0.5, help='km/s added in quadrature to epoch errors')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--max-err', type=float, default=5.0)
ap.add_argument('--ptp-over-err', type=float, default=10.0)
ap.add_argument('--include-nss', action='store_true')
a = ap.parse_args()



def nu_of(t, P, e, T0):
    M = 2 * np.pi * ((t - T0) / P % 1.0)
    E = kepler_E(M, e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def linsolve(t, v, w, P, e, T0):
    nu = nu_of(t, P, e, T0)
    X = np.column_stack([np.ones_like(t), np.cos(nu), np.sin(nu)])
    Xw = X * w[:, None]
    beta, *_ = np.linalg.lstsq(Xw, v * w, rcond=None)
    r = (v - X @ beta) * w
    return float(r @ r), beta


def params_from(beta, e):
    C, A, B = beta  # v = C + A cos nu + B sin nu ; A = K cos w, B = -K sin w
    K = np.hypot(A, B); om = np.arctan2(-B, A)
    gamma = C - K * e * np.cos(om)
    return K, om, gamma


def periodogram(t, v, w, freqs):
    """Weighted circular periodogram: chi2 of best sinusoid + offset at each frequency."""
    W = w**2; S = W.sum(); vbar = (W * v).sum() / S; y = v - vbar
    chi0 = (W * y * y).sum()
    ph = 2 * np.pi * np.outer(freqs, t)
    c, s = np.cos(ph), np.sin(ph)
    cb = (c * W).sum(1) / S; sb = (s * W).sum(1) / S
    c -= cb[:, None]; s -= sb[:, None]
    CC = (c * c * W).sum(1); SS = (s * s * W).sum(1); CS = (c * s * W).sum(1)
    YC = (c * y * W).sum(1); YS = (s * y * W).sum(1)
    det = CC * SS - CS**2
    red = (SS * YC**2 + CC * YS**2 - 2 * CS * YC * YS) / np.where(det > 0, det, np.inf)
    return chi0 - red, chi0


def fit_source(t, v, ev):
    t = np.asarray(t, float); v = np.asarray(v, float)
    w = 1 / np.sqrt(np.asarray(ev, float)**2 + a.floor**2)
    span = t.max() - t.min()
    fmin, fmax = 1 / (2.0 * span), 1 / 0.2
    df = 0.1 / span
    freqs = np.arange(fmin, fmax, df)
    chi = np.empty(len(freqs))
    for i in range(0, len(freqs), 20000):
        chi[i:i + 20000], chi0 = periodogram(t, v, w, freqs[i:i + 20000])
    order = np.argsort(chi)
    peaks = []
    for j in order:
        if all(abs(freqs[j] - f) > 3 * df for f in peaks):
            peaks.append(freqs[j])
        if len(peaks) >= 4:
            break
    grid = []
    for f in peaks:
        P0 = 1 / f
        best = (np.inf, None)
        for e in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75):
            for ph in (np.linspace(0, 1, 8, endpoint=False) if e > 0 else [0.0]):
                c2, beta = linsolve(t, v, w, P0, e, t.min() + ph * P0)
                if c2 < best[0]:
                    best = (c2, (P0, e, t.min() + ph * P0))
        grid.append(best)
    grid.sort(key=lambda x: x[0])
    res = []
    for _, (P_, e_, T_) in grid:

        def resid(x):
            P, ee, T0 = x
            ee = min(max(ee, 0.0), 0.97)
            return np.sqrt(max(linsolve(t, v, w, P, ee, T0)[0], 0)) * np.ones(1)

        def rfull(x):
            P, ee, T0, C, A, B = x
            nu = nu_of(t, P, min(max(ee, 0), 0.97), T0)
            return (v - (C + A * np.cos(nu) + B * np.sin(nu))) * w
        c2, beta = linsolve(t, v, w, P_, e_, T_)
        try:
            sol = least_squares(rfull, [P_, e_, T_, *beta], bounds=([P_ * 0.98, 0, T_ - P_, -2e3, -1e3, -1e3], [P_ * 1.02, 0.9, T_ + P_, 2e3, 1e3, 1e3]), x_scale='jac', max_nfev=200)
            if 2 * sol.cost < c2:
                P_, e_, T_ = sol.x[:3]; c2 = 2 * sol.cost; beta = sol.x[3:]
        except Exception:
            pass
        K, om, gam = params_from(beta, e_)
        res.append(dict(P=P_, e=e_, T0=T_, K=K, omega=np.degrees(om) % 360, gamma=gam, chi2=c2))
        if len(res) >= 2 and abs(np.log(res[-1]['P'] / res[0]['P'])) > 0.02:
            break
    res.sort(key=lambda r: r['chi2'])
    b = res[0]
    alt = next((r for r in res[1:] if abs(np.log(r['P'] / b['P'])) > 0.02), None)
    n = len(t)
    fm = 1.0361e-7 * (1 - b['e']**2)**1.5 * b['K']**3 * b['P']
    out = dict(n=n, span=span, chi2_const=chi0, chi2=b['chi2'], chi2_red=b['chi2'] / max(n - 6, 1), P=b['P'], e=b['e'], K=b['K'],
               omega=b['omega'], gamma=b['gamma'], T0=b['T0'], fm=fm, P_alt=alt['P'] if alt else np.nan, chi2_alt=alt['chi2'] if alt else np.nan,
               fm_alt=1.0361e-7 * (1 - alt['e']**2)**1.5 * alt['K']**3 * alt['P'] if alt else np.nan)
    # how much of the fit rests on single points: chi2 of the constant and orbit models after dropping the worst point
    nu = nu_of(t, b['P'], b['e'], b['T0'])
    c2b, beta = linsolve(t, v, w, b['P'], b['e'], b['T0'])
    r = (v - np.column_stack([np.ones_like(t), np.cos(nu), np.sin(nu)]) @ beta) * w
    out['max_resid_sig'] = float(np.max(np.abs(r)))
    W = w**2; y = v - (W * v).sum() / W.sum(); z = np.abs(y) * w; m = np.ones(n, bool); m[np.argmax(z)] = False
    vm = (W[m] * v[m]).sum() / W[m].sum(); out['chi2_const_drop1'] = float((W[m] * (v[m] - vm)**2).sum())
    out['phase_cov'] = float(1 - np.max(np.diff(np.sort(np.r_[(t - b['T0']) / b['P'] % 1, 1 + ((t - b['T0']) / b['P'] % 1).min()]))))
    return out


def do_chunk(args):
    ids, files = args
    t = ds.dataset(files).to_table(filter=ds.field('source_id').isin(ids)).to_pandas()
    rows = []
    for sid, g in t.groupby('source_id', sort=False):
        g = g.sort_values('t')
        try:
            r = fit_source(g.t.values, g.rv.values, g.rv_err.values)
            r.update(source_id=int(sid), frac_sb2=float(g.sb2.mean()), frac_eml=float(g.eml.mean()), vbroad_med=float(np.nanmedian(g.vbroad)),
                     grvs=float(np.nanmedian(g.grvs)), err_med=float(np.median(g.rv_err)), frac_out=float((g.p_out > 0.5).mean()))
        except Exception as ex:
            r = dict(source_id=int(sid), error=repr(ex)[:200])
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    summ = ds.dataset(f'{a.rvs}/summary').to_table().to_pandas()
    sel = summ[(summ.n >= a.min_n) & (summ.ptp > a.min_ptp) & (summ.chi2_red > a.min_chi2) & (summ.err_med < a.max_err) & (summ.ptp > a.ptp_over_err * summ.err_med)]
    nss = pq.read_table(a.nss, columns=['source_id']).column(0).to_numpy()
    sel = sel.assign(in_nss=sel.source_id.isin(nss))
    if not a.include_nss:
        sel = sel[~sel.in_nss]
    print('summary sources', len(summ), '| selected', len(sel), flush=True)
    files = sorted(glob.glob(f'{a.rvs}/epochs/*.parquet'))
    # group selected ids by the epoch file they live in (one file per input region file)
    by_file = {}
    for f in files:
        ids = pq.read_table(f, columns=['source_id']).column(0).to_numpy()
        hit = np.intersect1d(np.unique(ids), sel.source_id.values)
        if len(hit):
            by_file[f] = hit
    jobs = []
    for f, ids in by_file.items():
        for k in range(0, len(ids), 300):
            jobs.append((ids[k:k + 300].tolist(), [f]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(len(jobs), 'jobs', flush=True)
    parts = []; t0 = time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(do_chunk, jobs)):
            parts.append(r)
            if i % 50 == 0:
                print(i, sum(len(p) for p in parts), f'{(time.time()-t0)/60:.1f} min', flush=True)
    res = pd.concat(parts, ignore_index=True).merge(sel, on='source_id', how='left', suffixes=('', '_summ'))
    res.to_parquet(a.out)
    print('DONE', len(res), flush=True)
