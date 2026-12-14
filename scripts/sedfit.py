"""SED test: can a red-giant binary hide a hot main-sequence companion?

For each target this fits broadband photometry (see sed_phot.py) with
  model A: one giant (free Teff, radius, A_V; parallax as a nuisance parameter with a Gaussian
           prior from plx_corr +- plx_err),
  model B: giant + one main-sequence star of fixed mass M2 (Teff, L, logg from the MIST v1.2
           solar-metallicity isochrones at the ZAMS or at the intermediate-age MS, EEP 353),
           behind the same extinction, for M2 = 1..15 Msun,
  model C: giant + two equal main-sequence stars of M2/2 each (inner binary of a triple),
in two extinction variants: no prior on A_V, and a Gaussian A_V prior from the Bayestar19 3D
dust map (Green et al. 2019) at the parallax distance. A third, informational variant adds the
IGAPS U_RGO point compared with Bessell U (filter mismatch, extra 0.15 mag error).

Model photometry: MIST bolometric corrections (ATLAS12/SYNTHE spectra, [Fe/H] = 0, extinction
applied to the spectrum with the Cardelli, Clayton & Mathis 1989 law, R_V = 3.1), built by
sed_grid.py. Mbol_sun = 4.74.

Errors per band: sqrt(catalogue^2 + 0.03^2 (zero points/models) + filter-mismatch^2 + (k*s_var)^2),
where s_var = Gaia G epoch scatter estimated as e_G*sqrt(n_G) (at least 0.02), k = 1 for
single-epoch surveys, 0.5 for multi-epoch means (PS1, AllWISE), 0 for Gaia. If the best fit
still has chi2/dof > 1, every photometric error is scaled up by sqrt(chi2/dof) and everything
is refitted, so delta-chi2 limits are never tighter than the scatter the data show.

Limits: profile delta-chi2 against the best fit over A, B(all M2) (or A, C(all M2)); the
companion mass limit at 2 / 3 sigma is where delta-chi2 first exceeds 4 / 9 and stays above
for all larger M2 (1 parameter).

Usage (on the DGX, where the dust map and grids live):
  python sedfit.py --grid data/sed/sed_grid.npz --dust data/sed/dustmaps --out data/vet/sedfit_results.csv
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sed_phot

MBOL_SUN = 4.74
TSUN = 5772.
M2_GRID = np.round(np.arange(1.0, 15.01, 0.5), 2)
ZP_FLOOR = 0.03
U_MISMATCH = 0.15

TARGETS = [
    (448509553389134848, 'NY Cam', 4.1),
    (255761076229159168, 'EM* VES 843', 3.1),
    (513376517482773888, '', 6.8),
    (430640638318900096, '', 3.9),
    (253057484513966592, '', 2.3),
    (524923176282013824, '', 2.4),
    (204353276932174080, '', 2.8),
]


class Grid:
    def __init__(self, fn):
        z = np.load(fn)
        self.filters = list(z['filters'])
        self.interp = RegularGridInterpolator((z['teff'], z['logg'], z['av']), z['bc'], bounds_error=False, fill_value=None)
        self.ms = {k: z[k] for k in z.files if k.startswith('ms_')}
        self.av_max = float(z['av'].max())
        self.av_mist_max = float(z['av_mist_max']) if 'av_mist_max' in z.files else self.av_max

    def bc(self, teff, logg, av, idx):
        return self.interp([[teff, logg, av]])[0][idx]

    def ms_star(self, mass, phase):
        m = self.ms['ms_mass']
        v = tuple(float(np.interp(mass, m, self.ms[f'ms_{phase}_{q}'])) for q in ('log_L', 'log_Teff', 'log_g'))
        if not np.isfinite(v).all():  # MIST has no IAMS point below 0.64 Msun; such stars barely evolve
            v = tuple(float(np.interp(mass, m, self.ms[f'ms_zams_{q}'])) for q in ('log_L', 'log_Teff', 'log_g'))
        return v


def band_mags(grid, idx, logL, teff, logg, av, plx_mas):
    dm = 5 * np.log10(1000. / plx_mas) - 5
    return MBOL_SUN - 2.5 * logL - grid.bc(teff, logg, av, idx) + dm


def model_mags(grid, idx, theta, m1, comps):
    """theta = (Teff/1000, logR, Av, plx). comps = list of (logL, logTeff, logg). Returns total, giant, comp mags."""
    t, logR, av, plx = theta
    teff = 1000 * t
    logL = 2 * logR + 4 * np.log10(teff / TSUN)
    logg = np.log10(m1) - 2 * logR + 4.438
    mg = band_mags(grid, idx, logL, teff, logg, av, plx)
    if not comps:
        return mg, mg, None
    fc = 0.
    for (cl, ct, cg) in comps:
        fc = fc + 10 ** (-0.4 * band_mags(grid, idx, cl, 10 ** ct, cg, av, plx))
    mc = -2.5 * np.log10(fc)
    tot = -2.5 * np.log10(10 ** (-0.4 * mg) + fc)
    return tot, mg, mc


class Fitter:
    def __init__(self, grid, phot, plx, plx_err, m1, av_prior=None):
        self.grid, self.plx, self.plx_err, self.m1 = grid, plx, plx_err, m1
        self.av_prior = av_prior  # (mu, sigma) or None
        self.idx = np.array([grid.filters.index(p['model']) for p in phot])
        self.obs = np.array([p['mag'] for p in phot])
        self.sig = np.array([p['sigma'] for p in phot])
        self.scale = 1.0

    def resid(self, theta, comps):
        tot, _, _ = model_mags(self.grid, self.idx, theta, self.m1, comps)
        r = list((self.obs - tot) / (self.sig * self.scale))
        r.append((theta[3] - self.plx) / self.plx_err)
        if self.av_prior is not None:
            mu, sd = self.av_prior[0], self.av_prior[1]
            one_sided = len(self.av_prior) > 2 and self.av_prior[2]
            x = (theta[2] - mu) / sd
            r.append(min(x, 0.0) if one_sided else x)
        return np.array(r)

    def fit(self, comps=(), starts=None):
        comps = list(comps)
        lo = [3.0, 0.0, 0.0, max(0.02, self.plx - 6 * self.plx_err)]
        hi = [12.0, 2.8, self.grid.av_max, self.plx + 6 * self.plx_err]
        starts = list(starts or [])
        tgrid = (3.8, 4.6, 5.5, 7.0, 9.0) if not starts else (4.0, 5.5, 8.0)
        avgrid = (1.0, 2.5, 4.0) if not starts else (1.5, 3.5)
        base = [[t, 1.3, av, self.plx] for t in tgrid for av in avgrid]
        best = None
        for s0 in starts + base:
            s0 = np.clip(np.array(s0, float), np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(self.resid, s0, args=(comps,), bounds=(lo, hi), x_scale=[0.5, 0.1, 0.3, self.plx_err],
                                  diff_step=1e-4, max_nfev=400)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        chi2 = 2 * best.cost
        try:
            J = best.jac
            cov = np.linalg.inv(J.T @ J)
            err = np.sqrt(np.diag(cov))
        except Exception:
            err = np.full(4, np.nan)
        return dict(theta=best.x, chi2=chi2, err=err, comps=comps)

    def light_fraction(self, theta, comps, filt='Gaia_G_EDR3'):
        i = np.array([self.grid.filters.index(filt)])
        tot, mg, mc = model_mags(self.grid, i, theta, self.m1, comps)
        if mc is None:
            return 0.0
        return float(10 ** (-0.4 * (mc[0] - tot[0])))


def profile(fitter, fitA, family, phase):
    """Fit B (family='single') or C (family='pair') on the M2 grid. Returns list of fits."""
    out = []
    warm = [fitA['theta']]
    for m2 in M2_GRID:
        if family == 'single':
            comps = [fitter.grid.ms_star(m2, phase)]
        else:
            c = fitter.grid.ms_star(m2 / 2, phase)
            comps = [c, c]
        f = fitter.fit(comps, starts=warm + [fitA['theta']])
        f['m2'] = m2
        f['gfrac'] = fitter.light_fraction(f['theta'], comps)
        out.append(f)
        warm = [f['theta']]
    return out


def mass_limit(m, dchi2, level):
    """Smallest M2 above which dchi2 > level everywhere on the grid (linear crossing)."""
    above = dchi2 > level
    if not above[-1]:
        return np.inf  # not excluded anywhere up to the grid top... or excluded only in patches
    j = len(m) - 1
    while j > 0 and above[j - 1]:
        j -= 1
    if j == 0:
        return m[0]  # everything on the grid excluded
    x0, x1, y0, y1 = m[j - 1], m[j], dchi2[j - 1], dchi2[j]
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


def interp_at(m, y, x):
    if not np.isfinite(x):
        return np.nan
    return float(np.interp(x, m, y))


def prepare_points(points, s_var, with_u=False):
    use = []
    for p in points:
        p = dict(p)
        if p.get('excess_only'):
            continue
        if with_u and p['survey'] == 'IGAPS' and p['band'] == 'U_RGO':
            p['model'], p['use'], p['filter_mismatch'] = 'Bessell_U', True, U_MISMATCH
        if not p['use'] or p['model'] is None:
            continue
        e = p['err'] if p['err'] is not None else 0.1
        k = {'single': 1.0, 'johnson': 1.0, 'sloan': 1.0, 'mean': 0.5}[p['epoch_kind']]
        if p['survey'] == 'Gaia':
            k = 0.0
        p['sigma'] = float(np.sqrt(e ** 2 + ZP_FLOOR ** 2 + p.get('filter_mismatch', 0.0) ** 2 + (k * s_var) ** 2))
        use.append(p)
    return use


def run_variant(grid, phot, plx, plx_err, m1, av_prior):
    fitter = Fitter(grid, phot, plx, plx_err, m1, av_prior)
    nphot = len(phot)
    dof = nphot - 3
    res = {}
    for it in range(2):  # pass 2 with errors scaled to chi2/dof = 1 if needed
        fitA = fitter.fit()
        profs = {}
        for fam in ('single', 'pair'):
            for ph in ('zams', 'iams'):
                profs[(fam, ph)] = profile(fitter, fitA, fam, ph)
        allchi = [fitA['chi2']] + [f['chi2'] for p in profs.values() for f in p]
        chi_best = min(allchi)
        if it == 0:
            s2 = chi_best / max(dof, 1)
            if s2 <= 1.0:
                break
            fitter.scale = float(np.sqrt(s2))
    res['fitter'] = fitter
    res['A'] = fitA
    res['profs'] = profs
    res['dof'] = dof
    res['scale'] = fitter.scale
    res['chi2_A'] = fitA['chi2']
    return res


def summarize(res, prefix):
    out = {}
    A = res['A']
    t, logR, av, plx = A['theta']
    teff = 1000 * t
    out[f'{prefix}teff'] = round(teff)
    out[f'{prefix}teff_err'] = round(1000 * A['err'][0]) if np.isfinite(A['err'][0]) else np.nan
    out[f'{prefix}radius'] = round(10 ** logR, 1)
    out[f'{prefix}lum'] = round(10 ** (2 * logR + 4 * np.log10(teff / TSUN)))
    out[f'{prefix}av'] = round(av, 2)
    out[f'{prefix}av_err'] = round(A['err'][2], 2) if np.isfinite(A['err'][2]) else np.nan
    out[f'{prefix}plx_fit'] = round(plx, 4)
    out[f'{prefix}av_extrapolated'] = bool(av > res['fitter'].grid.av_mist_max)
    out[f'{prefix}A_at_bound'] = bool(av > res['fitter'].grid.av_max - 0.05 or t > 11.9 or t < 3.01)
    out[f'{prefix}chi2_A'] = round(A['chi2'], 2)
    out[f'{prefix}dof'] = res['dof']
    out[f'{prefix}err_scale'] = round(res['scale'], 2)
    for fam in ('single', 'pair'):
        for ph in ('zams', 'iams'):
            p = res['profs'][(fam, ph)]
            m = np.array([f['m2'] for f in p])
            chi = np.array([f['chi2'] for f in p])
            gf = np.array([f['gfrac'] for f in p])
            ref = min(A['chi2'], chi.min())
            d = chi - ref
            key = f'{prefix}{fam}_{ph}_'
            out[key + 'best_m2'] = float(m[np.argmin(chi)]) if chi.min() < A['chi2'] - 1e-6 else 0.0
            out[key + 'dchi2_A_vs_best'] = round(A['chi2'] - ref, 2)
            for lvl, nm in ((4, '2s'), (9, '3s')):
                lim = mass_limit(m, d, lvl)
                out[key + f'lim{nm}'] = lim
                out[key + f'gfrac{nm}'] = round(interp_at(m, gf, lim), 3) if np.isfinite(lim) else np.nan
            # fits pinned at the grid/parameter bounds (A_V = 6 is the MIST grid edge): a limit set by
            # such fits is not trustworthy
            hits = [float(f['m2']) for f in p if f['theta'][2] > res['fitter'].grid.av_max - 0.05 or f['theta'][0] > 11.9 or f['theta'][0] < 3.01]
            lim3 = out[key + 'lim3s']
            out[key + 'bound_hits'] = ' '.join(f'{h:g}' for h in hits)
            ext = [float(f['m2']) for f in p if f['theta'][2] > res['fitter'].grid.av_mist_max]
            out[key + 'av_extrap_m2'] = ' '.join(f'{h:g}' for h in ext)
            # bound hits only raise chi2, so they can only fake an exclusion: flag when any pinned fit
            # sits at or above the claimed 3-sigma limit
            out[key + 'lim_bound_affected'] = bool(np.isfinite(lim3) and any(h >= lim3 - 0.5 for h in hits))
            out[key + 'dchi2_curve'] = json.dumps({float(a): round(float(b), 2) for a, b in zip(m, d)})
    return out


def verdict(lim3, lim2, floor, bound=False):
    if bound:
        return 'unreliable (fit at A_V/Teff bound)'
    if np.isfinite(lim3) and lim3 <= floor:
        return 'excluded (3 sigma)'
    if np.isfinite(lim2) and lim2 <= floor:
        return 'excluded at 2 sigma only'
    return 'not excluded'


# ---------------------------------------------------------------- dust prior
def dust_prior(grid, l, b, plx, plx_err, dust_dir, nsamp=400, seed=1):
    from dustmaps.config import config
    config['data_dir'] = dust_dir
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from dustmaps.bayestar import BayestarQuery
    global _BQ
    if '_BQ' not in globals():
        _BQ = BayestarQuery(version='bayestar2019', max_samples=None)
    rng = np.random.default_rng(seed)
    p = rng.normal(plx, plx_err, nsamp)
    p = p[p > 0.02]
    d = 1000. / p
    c = SkyCoord(l=np.full(len(d), l) * u.deg, b=np.full(len(d), b) * u.deg, distance=d * u.pc, frame='galactic')
    e, flags = _BQ(c, mode='random_sample', return_flags=True)
    e = np.asarray(e, float)
    c0 = SkyCoord(l=l * u.deg, b=b * u.deg, distance=(1000. / plx) * u.pc, frame='galactic')
    e_med, fl0 = _BQ(c0, mode='percentile', pct=[16, 50, 84], return_flags=True)
    # A_V per unit Bayestar19 reddening: Green+2019 R_b for PS1 grizy + 2MASS JHKs, mapped onto the
    # MIST/CCM89 A_b/A_V of a 4500 K giant at A_V = 3
    R = {'PS_g': 3.518, 'PS_r': 2.617, 'PS_i': 1.971, 'PS_z': 1.549, 'PS_y': 1.263, '2MASS_J': 0.7927, '2MASS_H': 0.4690, '2MASS_Ks': 0.3026}
    idx = np.array([grid.filters.index(k) for k in R])
    a = (grid.bc(4500, 2.0, 0.0, idx) - grid.bc(4500, 2.0, 3.0, idx)) / 3.0
    r = np.array(list(R.values()))
    k = float(np.sum(r * a) / np.sum(a * a))
    av = k * e
    mu = float(np.nanmedian(av))
    sd = float(np.nanstd(av))
    reliable = bool(np.asarray(fl0['reliable_dist']).item())
    conv = bool(np.asarray(fl0['converged']).item())
    # sample + distance spread, map-unit -> A_V conversion and extinction law (15%), floor 0.1 mag
    sig = float(np.sqrt(sd ** 2 + (0.15 * mu) ** 2 + 0.10 ** 2))
    # beyond the map's reliable distance the value is effectively a lower limit (dust keeps
    # accumulating behind the last constrained distance): the prior is then one-sided
    # (penalise only A_V below the map value)
    return dict(av=mu, av_sig=sig, av_sample_sd=sd, k_av_per_E=k, E_pct=[float(x) for x in np.ravel(e_med)],
                reliable_dist=reliable, converged=conv)


# ---------------------------------------------------------------- injection test
def injection(grid, phot, plx, plx_err, m1, av_prior, theta_true, m_inj, phase_inj, nreal, seed, scale):
    rng = np.random.default_rng(seed)
    f0 = Fitter(grid, phot, plx, plx_err, m1, av_prior)
    comps = [grid.ms_star(m_inj, phase_inj)] if m_inj > 0 else []
    true_mags, _, _ = model_mags(grid, f0.idx, theta_true, m1, comps)
    gfrac_true = f0.light_fraction(theta_true, comps)
    rows = []
    for k in range(nreal):
        ph = []
        for p, mt in zip(phot, true_mags):
            q = dict(p)
            q['mag'] = float(mt + rng.normal(0, p['sigma'] * scale))
            q['sigma'] = p['sigma'] * scale
            ph.append(q)
        plx_obs = float(rng.normal(theta_true[3], plx_err))
        prior = None if av_prior is None else (float(rng.normal(theta_true[2], av_prior[1])), av_prior[1]) + tuple(av_prior[2:])
        f = Fitter(grid, ph, plx_obs, plx_err, m1, prior)
        fA = f.fit()
        prof = profile(f, fA, 'single', 'zams')
        m = np.array([x['m2'] for x in prof]); chi = np.array([x['chi2'] for x in prof])
        ref = min(fA['chi2'], chi.min())
        d = chi - ref
        rows.append(dict(real=k, chi2_A=fA['chi2'], dchi2_A=fA['chi2'] - ref, best_m2=float(m[np.argmin(chi)]) if chi.min() < fA['chi2'] else 0.0,
                         lim2s=mass_limit(m, d, 4), lim3s=mass_limit(m, d, 9),
                         dchi2_at_inj=float(np.interp(m_inj, m, d)) if m_inj >= 1 else np.nan,
                         teff_A=1000 * fA['theta'][0], av_A=fA['theta'][2]))
    return pd.DataFrame(rows), gfrac_true


# ---------------------------------------------------------------- main
def load_targets(cand_fn):
    d = pd.read_parquet(cand_fn)
    ids = [t[0] for t in TARGETS]
    d = d[d.source_id.isin(ids)].set_index('source_id')
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', required=True)
    ap.add_argument('--dust', required=True, help='dustmaps data_dir holding bayestar2019')
    ap.add_argument('--cand', default='data/anchored_all.parquet')
    ap.add_argument('--out', default='data/vet/sedfit_results.csv')
    ap.add_argument('--cache', default='data/vet/sed_phot')
    ap.add_argument('--only', default='', help='comma-separated source_ids')
    ap.add_argument('--ninj', type=int, default=30)
    ap.add_argument('--skip-inj', action='store_true')
    ap.add_argument('--inj-targets', default='', help='comma-separated source_ids for the injection test (default: NY Cam)')
    ap.add_argument('--inj-masses', default='4,0', help='injected ZAMS masses (0 = no companion)')
    ap.add_argument('--inj-out', default='')
    ap.add_argument('--add', default='', help='extra targets: sid:floor[:name],...')
    ap.add_argument('--drop', default='', help='comma-separated surveys to leave out (robustness checks), e.g. IGAPS,APASS9')
    args = ap.parse_args()
    for a in [x for x in args.add.split(',') if x]:
        q = a.split(':'); TARGETS.append((int(q[0]), q[2] if len(q) > 2 else '', float(q[1])))

    grid = Grid(args.grid)
    cand = load_targets(args.cand)
    rows, details = [], {}
    for sid, name, floor in TARGETS:
        if args.only and str(sid) not in args.only.split(','):
            continue
        t0 = time.time()
        c = cand.loc[sid]
        ph = sed_phot.collect(sid, float(c.ra), float(c.dec), cache_dir=args.cache)
        drop = [x for x in args.drop.split(',') if x]
        if drop:
            ph = dict(ph, points=[dict(p, use=False, why='left out (--drop)') if p['survey'] in drop else p for p in ph['points']])
        g = [p for p in ph['points'] if p['survey'] == 'Gaia' and p['band'] == 'G']
        s_var = 0.02
        if g and g[0].get('n_obs'):
            s_var = max(0.02, g[0]['err'] * np.sqrt(g[0]['n_obs']))
        m1 = float(np.clip(c.m1, 1.0, 6.0)) if np.isfinite(c.m1) else 2.0
        plx, plx_err = float(c.plx_corr), float(c.plx_err)
        dp = dust_prior(grid, float(c.l), float(c.b), plx, plx_err, args.dust)
        row = dict(source_id=sid, name=name, m2_floor_given=floor, m2_floor_table=round(float(c.m2_floor), 2), ra=float(c.ra), dec=float(c.dec),
                   l=round(float(c.l), 3), b=round(float(c.b), 3), g_mag=round(float(c.g_mag), 3), plx_corr=plx, plx_err=plx_err, m1_for_logg=m1,
                   gaia_var_sigma=round(s_var, 3), gsp_teff=float(c.teff), gsp_ag=float(c.ag), gsp_av_approx=round(float(c.ag) / 0.79, 2) if np.isfinite(c.ag) else np.nan,
                   dust_av=round(dp['av'], 2), dust_av_sig=round(dp['av_sig'], 2), dust_reliable_dist=dp['reliable_dist'], dust_converged=dp['converged'],
                   dust_E_p16_50_84=json.dumps([round(x, 3) for x in dp['E_pct']]), k_av_per_E=round(dp['k_av_per_E'], 3))
        variants = {'np_': None, 'dp_': (dp['av'], dp['av_sig'], not dp['reliable_dist'])}
        row['dust_prior_one_sided'] = not dp['reliable_dist']
        phot = prepare_points(ph['points'], s_var)
        has_u = any(p['survey'] == 'IGAPS' and p['band'] == 'U_RGO' for p in ph['points'])
        row['n_bands'] = len(phot)
        row['bands'] = ' '.join(f"{p['survey']}:{p['band']}" for p in phot)
        row['dropped'] = '; '.join(f"{p['survey']}:{p['band']} ({p['why']})" for p in ph['points'] if not p['use'] and not p.get('excess_only'))
        row['phot_log'] = '; '.join(ph['log'])
        det = {}
        for pre, prior in variants.items():
            res = run_variant(grid, phot, plx, plx_err, m1, prior)
            row.update(summarize(res, pre))
            det[pre] = res
        if has_u:
            photu = prepare_points(ph['points'], s_var, with_u=True)
            res = run_variant(grid, photu, plx, plx_err, m1, variants['dp_'])
            su = summarize(res, 'dpU_')
            row.update({k: v for k, v in su.items() if k.startswith('dpU_') and ('lim' in k or k in ('dpU_teff', 'dpU_av', 'dpU_chi2_A', 'dpU_err_scale', 'dpU_dof'))})
        # IR excess check (dust-prior single-giant fit)
        resd = det['dp_']
        for p in ph['points']:
            if p.get('excess_only') and p['err'] is not None:
                i = np.array([grid.filters.index(p['model'])])
                mm, _, _ = model_mags(grid, i, resd['A']['theta'], m1, [])
                sig = np.sqrt(p['err'] ** 2 + 0.03 ** 2 + s_var ** 2)
                row[f"ir_excess_{p['band']}_mag"] = round(float(mm[0] - p['mag']), 3)
                row[f"ir_excess_{p['band']}_sig"] = round(float((mm[0] - p['mag']) / sig), 1)
        # residuals of the dust-prior giant fit, per band
        f = resd['fitter']
        mm, _, _ = model_mags(grid, f.idx, resd['A']['theta'], m1, [])
        row['dp_resid'] = json.dumps({f"{p['survey']}:{p['band']}": round(float(o - m_), 3) for p, o, m_ in zip(phot, f.obs, mm)})
        # verdicts: conservative = ZAMS companion (faintest for its mass), weaker of the two extinction variants
        for fam in ('single', 'pair'):
            for ph_ in ('zams', 'iams'):
                l3 = max(row[f'np_{fam}_{ph_}_lim3s'], row[f'dp_{fam}_{ph_}_lim3s'])
                l2 = max(row[f'np_{fam}_{ph_}_lim2s'], row[f'dp_{fam}_{ph_}_lim2s'])
                bnp, bdp = row[f'np_{fam}_{ph_}_lim_bound_affected'], row[f'dp_{fam}_{ph_}_lim_bound_affected']
                row[f'verdict_{fam}_{ph_}'] = verdict(l3, l2, floor, bnp or bdp)
                row[f'verdict_{fam}_{ph_}_dustprior_only'] = verdict(row[f'dp_{fam}_{ph_}_lim3s'], row[f'dp_{fam}_{ph_}_lim2s'], floor, bdp)
        rows.append(row)
        details[sid] = det
        print(f'{sid} {name}: done in {time.time() - t0:.0f}s  np Teff {row["np_teff"]} Av {row["np_av"]} | dp Teff {row["dp_teff"]} Av {row["dp_av"]} (prior {row["dust_av"]}+-{row["dust_av_sig"]}) '
              f'| single ZAMS 3s lim np {row["np_single_zams_lim3s"]:.2f} dp {row["dp_single_zams_lim3s"]:.2f} floor {floor} -> {row["verdict_single_zams"]}', flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print('wrote', args.out)

    if args.skip_inj:
        return
    # injection test: default NY Cam; inject a ZAMS companion into the best single-giant model
    inj_ids = [int(x) for x in args.inj_targets.split(',') if x] or [TARGETS[0][0]]
    inj_ids = [i for i in inj_ids if i in details] or [list(details)[0]]
    masses = [float(x) for x in args.inj_masses.split(',')]
    inj_rows = []
    for sid in inj_ids:
        c = cand.loc[sid]
        r0 = out[out.source_id == sid].iloc[0]
        ph = sed_phot.collect(sid, float(c.ra), float(c.dec), cache_dir=args.cache)
        g = [p for p in ph['points'] if p['survey'] == 'Gaia' and p['band'] == 'G'][0]
        s_var = max(0.02, g['err'] * np.sqrt(g['n_obs']))
        phot = prepare_points(ph['points'], s_var)
        for pre in ('dp_', 'np_'):
            res = details[sid][pre]
            prior = None if pre == 'np_' else (float(r0.dust_av), float(r0.dust_av_sig), bool(r0.dust_prior_one_sided))
            for m_inj in masses:
                df, gf = injection(grid, phot, float(c.plx_corr), float(c.plx_err), float(r0.m1_for_logg), prior, res['A']['theta'],
                                   m_inj, 'zams', args.ninj, seed=7 + int(10 * m_inj), scale=res['scale'])
                df['source_id'] = sid
                df['variant'] = pre.strip('_')
                df['m_inj'] = m_inj
                df['gfrac_inj'] = gf
                inj_rows.append(df)
                print(f'injection {sid} {pre} M={m_inj}: G-light fraction {gf:.3f}; dchi2(A vs best) median {df.dchi2_A.median():.1f}; '
                      f'frac A rejected >9: {(df.dchi2_A > 9).mean():.2f}; best_m2 median {df.best_m2.median()}; '
                      f'frac injected mass excluded at 2s: {(df.dchi2_at_inj > 4).mean() if m_inj else float("nan"):.2f}; '
                      f'lim3s median {df.lim3s.replace(np.inf, 99).median()}', flush=True)
    inj = pd.concat(inj_rows)
    inj_fn = args.inj_out or os.path.join(os.path.dirname(args.out), 'sedfit_injection.csv')
    inj.to_csv(inj_fn, index=False)
    print('wrote', inj_fn)


if __name__ == '__main__':
    main()
