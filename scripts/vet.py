"""Deep vetting of individual candidates: raw epoch RVs + epoch astrometry, joint MCMC.

Usage: vet.py <data_dir> <source_id> [<source_id> ...]
For each source:
  1. independent Keplerian fit to the Gaia epoch radial velocities (is the published SB1 real?)
  2. astrometric wobble at the spectroscopic period vs the wobble at unrelated periods (null test)
  3. orbit model vs scan-angle artefact model
  4. joint astrometry + RV MCMC with the photocentre amplitude left free -> inclination, the
     light ratio limit of the companion, and a companion-mass floor valid for any primary mass.
"""
import glob, json, os, sys, warnings
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4, io, orbit
from bhsearch.orbit import Epochs, YEAR, K_CONST, kepler_E, xy, campbell_to_thiele_innes

warnings.filterwarnings('ignore')
D = sys.argv[1]
ids = [int(x) for x in sys.argv[2:]]
os.makedirs(f'{D}/vet', exist_ok=True)
SPEC = {'SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1', 'AstroSpectroSB1'}
nss = pq.read_table(f'{D}/derived_nss_orbits.parquet').to_pandas()
nss = nss[nss.source_id.isin(ids)]


def local_epochs(sid):
    lst = gdr4.listing(gdr4.EPOCH_ASTROMETRY)
    names = [k.split('/')[-1] for k, _ in lst[gdr4.region_of(sid, lst)]]
    parts = []
    for n in names:
        p = f'{D}/epochs_astro/{n}'
        if os.path.exists(p):
            t = pq.read_table(p, filters=[('source_id', '=', sid)])
            if t.num_rows:
                parts.append(t)
    if not parts:
        return None
    g = pa.concat_tables(parts).to_pandas().sort_values('t')
    ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values,
                g_mag=float(np.nanmedian(g.g_mag)))
    ep.frac_multipeak = float(g.multipeak.mean())
    return ep


def rv_model(t, P, e, om, T0, K, gamma):
    E = kepler_E(2 * np.pi * (t - T0) / P, e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return gamma + K * (np.cos(nu + om) + e * np.cos(om))


def rv_fit(t, v, s, P0=None):
    """Keplerian fit to RVs. Blind period search unless P0 is given. Returns dict."""
    from scipy.optimize import least_squares
    span = t.max() - t.min()
    w = 1 / s**2
    def circ_chi2(P):
        ph = 2 * np.pi * t / P
        Dm = np.column_stack([np.ones_like(t), np.cos(ph), np.sin(ph)]) / s[:, None]
        b, *_ = np.linalg.lstsq(Dm, v / s, rcond=None)
        r = v / s - Dm @ b
        return float(r @ r)
    periods = 1 / np.arange(1 / (1.5 * span), 1 / 0.5, 0.1 / span)
    pg = np.array([circ_chi2(P) for P in periods])
    chi2_const = float(np.sum(w * (v - np.sum(w * v) / w.sum()) ** 2))
    cands = [P0] if P0 else []
    for i in np.argsort(pg):
        if all(abs(np.log(periods[i] / p)) > 0.03 for p in cands):
            cands.append(periods[i])
        if len(cands) >= 5:
            break
    best = None
    for Pc in cands:
        for e0 in (0.0, 0.3, 0.6):
            for ph in (0.0, 0.25, 0.5, 0.75):
                x0 = [np.log(Pc), e0 * 0.7, e0 * 0.7, ph, np.std(v) * 1.4, np.median(v)]
                def res(x):
                    e = min(np.hypot(x[1], x[2]), 0.97)
                    return (v - rv_model(t, np.exp(x[0]), e, np.arctan2(x[2], x[1]), x[3] * np.exp(x[0]), x[4], x[5])) / s
                try:
                    o = least_squares(res, x0, x_scale=[0.01, 0.1, 0.1, 0.1, 5, 5], max_nfev=200)
                except Exception:
                    continue
                if best is None or o.cost < best[0]:
                    best = (o.cost, o.x, Pc)
    x = best[1]
    e = min(np.hypot(x[1], x[2]), 0.97)
    P = float(np.exp(x[0]))
    K = float(abs(x[4])); om = float(np.degrees(np.arctan2(x[2], x[1]) + (np.pi if x[4] < 0 else 0)) % 360)
    return dict(P=P, e=float(e), omega=om, T0=float((x[3] * P) % P), K=K, gamma=float(x[5]), chi2=float(2 * best[0]), chi2_const=chi2_const,
                n=len(t), periodogram_best=float(periods[np.argmin(pg)]), f_spec=1.0361e-7 * (1 - e * e) ** 1.5 * K**3 * P)


def null_test(ep, P, e, T0, n=400, seed=3):
    """Wobble statistic at the true period vs at unrelated periods (same e, random phase)."""
    rng = np.random.default_rng(seed)
    real = orbit.fit_anchored(ep, P, e, T0, n_mc=0)['ti_stat']
    out = []
    for _ in range(n):
        Pr = P * np.exp(rng.uniform(-0.7, 0.7))
        if abs(np.log(Pr / P)) < 0.06:
            continue
        out.append(orbit.fit_anchored(ep, Pr, e, rng.uniform(0, Pr), n_mc=0)['ti_stat'])
    out = np.array(out)
    return real, float(np.median(out)), float(np.percentile(out, 99)), float((out >= real).mean())


def joint_mcmc(ep, rv, p0, nwalk=48, nsteps=6000, seed=5):
    """Joint fit. Free: 5 astrometric, P, e cos w, e sin w, phase, K, gamma, a0, cos i, Omega,
    astrometric jitter, RV jitter. The photocentre amplitude a0 is NOT tied to K."""
    import emcee
    t_rv, v, sv = rv
    base = orbit._base_design(ep)
    s_, c_ = np.sin(ep.theta), np.cos(ep.theta)

    def unpack(x):
        P = np.exp(x[5]); e = np.hypot(x[6], x[7]); om = np.arctan2(x[7], x[6])
        return P, e, om, x[8] * P

    def lnp(x):
        P, e, om, T0 = unpack(x)
        if not (e < 0.97 and x[11] > 0 and -1 < x[12] < 1 and 0 <= x[13] < 2 * np.pi and x[9] > 0 and x[14] >= 0 and x[15] >= 0 and x[2] > 0):
            return -np.inf
        inc = np.arccos(x[12])
        # astrometric convention: photocentre orbit; RV omega refers to the visible star.
        A, B, F, G = campbell_to_thiele_innes(x[11], inc, om + np.pi, x[13])
        X, Y, _ = xy(ep.t, P, e, T0)
        m = base @ x[:5] + (B * X + G * Y) * s_ + (A * X + F * Y) * c_
        sa2 = ep.sig**2 + x[14] ** 2
        ll = -0.5 * np.sum((ep.w - m) ** 2 / sa2 + np.log(sa2))
        sv2 = sv**2 + x[15] ** 2
        ll += -0.5 * np.sum((v - rv_model(t_rv, P, e, om, T0, x[9], x[10])) ** 2 / sv2 + np.log(sv2))
        return ll

    rng = np.random.default_rng(seed)
    scale = np.array([0.02, 0.02, 0.01, 0.01, 0.01, 1e-4, 0.01, 0.01, 0.003, 0.5, 0.3, 0.01, 0.02, 0.03, 0.005, 0.2])
    start = p0 + scale * rng.normal(size=(nwalk, len(p0)))
    start[:, 14] = np.abs(start[:, 14]); start[:, 15] = np.abs(start[:, 15]); start[:, 13] %= 2 * np.pi
    start[:, 12] = np.clip(start[:, 12], -0.98, 0.98); start[:, 11] = np.abs(start[:, 11])
    sam = emcee.EnsembleSampler(nwalk, len(p0), lnp)
    sam.run_mcmc(start, nsteps, progress=False)
    ch = sam.get_chain(discard=nsteps // 2, thin=10, flat=True)
    return ch, float(np.mean(sam.acceptance_fraction))


rv_tab = gdr4.fetch_sources(gdr4.EPOCH_RVS, ids, columns=io.RV_COLUMNS)
pq.write_table(rv_tab, f'{D}/vet/rv_epochs_{ids[0]}_{len(ids)}.parquet')
rvs = io.rvs_by_source(rv_tab)
summary = []
for sid in ids:
    print('=' * 100); print('SOURCE', sid)
    ep = local_epochs(sid)
    if ep is None:
        t = gdr4.fetch_sources(gdr4.EPOCH_ASTROMETRY, [sid], columns=io.ASTRO_COLUMNS)
        ep = io.epochs_by_source(t).get(sid)
    rows = nss[(nss.source_id == sid) & nss.solution_type.isin(SPEC)]
    if ep is None or sid not in rvs or rows.empty:
        print('  missing data: astrometry', ep is not None, 'rv', sid in rvs, 'spectroscopic orbit', not rows.empty); continue
    s = rows.iloc[0]
    t_rv, v, sv = rvs[sid]
    print(f'  published {s.solution_type}: P={s.period:.3f} e={s.eccentricity:.3f} K={s.semi_amplitude_primary:.2f} omega={s.arg_periastron:.1f} sig={s.significance:.1f}')
    print(f'  data: {len(ep)} astrometric transits (median error {np.median(ep.sig):.3f} mas), {len(v)} valid RV epochs (median error {np.median(sv):.2f} km/s, range {v.min():.1f}..{v.max():.1f})')
    blind = rv_fit(t_rv, v, sv)
    anch = rv_fit(t_rv, v, sv, P0=s.period)
    print(f"  RV-only blind refit: P={blind['P']:.3f} e={blind['e']:.3f} K={blind['K']:.2f} omega={blind['omega']:.1f} chi2={blind['chi2']:.1f} (constant: {blind['chi2_const']:.1f}, n={blind['n']}) f_spec={blind['f_spec']:.3f}")
    real, med, p99, pval = null_test(ep, s.period, s.eccentricity, s.t_periastron)
    print(f'  astrometric wobble statistic at the RV period: {real:.1f}; at unrelated periods: median {med:.1f}, 99th pct {p99:.1f}; fraction of unrelated periods as strong: {pval:.4f}')
    a = orbit.fit_anchored(ep, s.period, s.eccentricity, s.t_periastron)
    chi2_scan = orbit.scan_angle_chi2(ep)
    print(f"  chi2: single star {a['chi2_single']:.1f}, + scan-angle artefact model {chi2_scan:.1f}, + orbit at RV period {a['chi2_orbit']:.1f} (n={a['n']}); multipeak fraction {ep.frac_multipeak:.3f}")
    if os.environ.get('VET_QUICK'):
        with open(f'{D}/vet/quick.jsonl', 'a') as fq:
            fq.write(json.dumps(dict(source_id=int(sid), pub_P=float(s.period), pub_K=float(s.semi_amplitude_primary), n_rv=int(len(v)), rv_err_med=float(np.median(sv)),
                                     blind_P=blind['P'], blind_K=blind['K'], blind_e=blind['e'], blind_chi2=blind['chi2'], chi2_const=blind['chi2_const'],
                                     anch_K=anch['K'], anch_e=anch['e'], anch_chi2=anch['chi2'], null_real=float(real), null_p99=float(p99), null_frac=float(pval),
                                     chi2_single=float(a['chi2_single']), chi2_scan=float(chi2_scan), chi2_orbit=float(a['chi2_orbit']), n_astro=int(a['n']))) + '\n')
        continue
    # joint MCMC
    e0, om0 = blind['e'] if abs(np.log(blind['P'] / s.period)) < 0.02 else s.eccentricity, np.radians(s.arg_periastron)
    b9 = np.linalg.lstsq(np.hstack([orbit._base_design(ep), orbit._orbit_design(ep, s.period, s.eccentricity, s.t_periastron)]) / ep.sig[:, None], ep.w / ep.sig, rcond=None)[0]
    inc0 = np.radians(a['inc'])
    best = None
    for Om0 in (np.radians(a['Omega']), np.radians(a['Omega']) + np.pi):   # RV breaks the node ambiguity
        for incx in (inc0, np.pi - inc0):
            p0 = np.array(list(b9[:5]) + [np.log(s.period), s.eccentricity * np.cos(om0), s.eccentricity * np.sin(om0), (s.t_periastron % s.period) / s.period,
                                         s.semi_amplitude_primary, s.center_of_mass_velocity if np.isfinite(s.center_of_mass_velocity) else np.median(v),
                                         a['a0'], np.cos(incx), Om0 % (2 * np.pi), 0.02, 1.0])
            ch, acc = joint_mcmc(ep, (t_rv, v, sv), p0, nsteps=1500)
            # keep the mode with the best likelihood proxy (smallest astrometric jitter + residual)
            score = np.median(ch[:, 14])
            if best is None or score < best[0]:
                best = (score, p0, np.median(ch, axis=0))
    ch, acc = joint_mcmc(ep, (t_rv, v, sv), best[2], nsteps=8000)
    P = np.exp(ch[:, 5]); e = np.hypot(ch[:, 6], ch[:, 7]); K = ch[:, 9]; a0 = ch[:, 11]; inc = np.degrees(np.arccos(ch[:, 12])); plx = ch[:, 2]
    # distance needs the zero-point corrected parallax (tentative_parallax_bias; 7 uas uncertainty as in the Gaia BH paper)
    import pyarrow.dataset as _ds
    _b = _ds.dataset(f'{D}/derived_sources_rv.parquet').to_table(columns=['tentative_parallax_bias'], filter=_ds.field('source_id') == sid).to_pandas()
    bias = float(_b.tentative_parallax_bias.iloc[0]) if len(_b) and np.isfinite(_b.tentative_parallax_bias.iloc[0]) else -0.058
    plx = plx - bias + np.random.default_rng(1).normal(0, 0.007, len(plx))
    sini = np.sin(np.radians(inc))
    a1sini = 9.1913e-5 * K * P * np.sqrt(1 - e**2)
    ratio = a0 * sini / (plx * a1sini)
    fspec = 1.0361e-7 * (1 - e**2) ** 1.5 * K**3 * P
    floor = fspec / sini**3
    q = lambda x: np.round(np.percentile(x, [2.5, 16, 50, 84, 97.5]), 4).tolist()
    res = dict(source_id=sid, g_mag=ep.g_mag, n_astro=len(ep), n_rv=len(v), P=q(P), e=q(e), K=q(K), a0=q(a0), inc=q(inc), parallax=q(plx), ratio=q(ratio),
               f_spec=q(fspec), m2_floor=q(floor), astro_jitter=q(ch[:, 14]), rv_jitter=q(ch[:, 15]), acceptance=acc,
               rv_blind_P=blind['P'], rv_blind_chi2=blind['chi2'], rv_chi2_const=blind['chi2_const'], null_real=real, null_p99=p99, null_frac=pval,
               chi2_single=a['chi2_single'], chi2_scan=chi2_scan, chi2_orbit=a['chi2_orbit'], pub_P=float(s.period), pub_K=float(s.semi_amplitude_primary))
    summary.append(res)
    print(f"  JOINT MCMC (acceptance {acc:.2f}); percentiles 2.5/16/50/84/97.5:")
    for k in ('P', 'e', 'K', 'a0', 'inc', 'parallax', 'ratio', 'f_spec', 'm2_floor', 'astro_jitter', 'rv_jitter'):
        print(f'    {k:13s}', res[k])
    np.save(f'{D}/vet/chain_{sid}.npy', ch.astype(np.float32))
    np.savez(f'{D}/vet/data_{sid}.npz', t=ep.t, w=ep.w, sig=ep.sig, theta=ep.theta, f=ep.f, t_rv=t_rv, v=v, sv=sv)
with open(f'{D}/vet/summary_{ids[0]}_{len(ids)}.json', 'w') as f:
    json.dump(summary, f, indent=1)
