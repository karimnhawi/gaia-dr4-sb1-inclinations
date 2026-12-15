"""Vetting of the HESS J0632+057 astrometric signal.

  vet.py self   injection and null tests on the star's own epochs (bootstrapped residuals)
  vet.py comp   the same search on comparison bright stars, with and without an injected orbit

The search is fixed in advance: P = 317.3 d (Adams+2021), then either a circular orbit or
the best of a grid over e (0-0.9) and periastron phase.
"""
import glob, sys, warnings
from dataclasses import replace
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
P0 = 317.3
SID = 3131822364779745536
ES = np.arange(0, 0.91, 0.1)
PHS = np.arange(0, 1, 0.05)
PSCAN = np.arange(290, 345.1, 1.0)


def circ(ep, P=P0):
    f = orbit.fit_anchored(ep, P, 0.0, 0.0, n_mc=0)
    return dict(gain=f['chi2_single'] - f['chi2_orbit'], d=f['dchi2'], a0=f['a0'] * 1e3, inc=f['inc'], scale=f['scale'])


def grid(ep, P=P0):
    best = None
    for e in ES:
        for ph in (PHS if e > 0 else [0.0]):
            f = orbit.fit_anchored(ep, P, e, ph * P, n_mc=0)
            if best is None or f['chi2_orbit'] < best['chi2_orbit']:
                best = dict(f, e=e, ph=ph)
    return dict(gain=best['chi2_single'] - best['chi2_orbit'], d=best['dchi2'], a0=best['a0'] * 1e3, inc=best['inc'], e=best['e'])


def pscan(ep):
    """Largest scaled chi2 gain of a circular orbit over 290-345 d."""
    _, c5, _ = orbit.fit_single(ep)
    c9 = orbit.circular_periodogram(ep, PSCAN)
    j = c9.argmin()
    return (c5 - c9[j]) / max(c9[j] / (len(ep) - 9), 1.0), PSCAN[j]


def orbit_signal(ep, a0_uas, e, inc, om, Om, T0, P=P0):
    ti = orbit.campbell_to_thiele_innes(a0_uas * 1e-3, inc, om, Om)
    return orbit._orbit_design(ep, P, e, T0) @ np.array(ti)


def random_orbit(rng):
    return np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, P0)


def pct(v, q=(16, 50, 84)):
    return ' / '.join(f'{x:.0f}' for x in np.percentile(v, q))


def run_self():
    ep = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    rng = np.random.default_rng(11)
    c, g, (ps, pp) = circ(ep), grid(ep), pscan(ep)
    print(f'HESS J0632+057 itself: circular gain/scale {c["d"]:.1f} a0 {c["a0"]:.0f} uas i {c["inc"]:.0f} | grid gain/scale {g["d"]:.1f} a0 {g["a0"]:.0f} e {g["e"]:.1f} i {g["inc"]:.0f} | period scan {ps:.1f} at {pp:.0f} d')
    # zero-noise round trip
    inc, om, Om, T0 = 1.2, 4.0, 1.0, 50.0
    clean = replace(ep, w=orbit_signal(ep, 100, 0.4, inc, om, Om, T0))
    f = orbit.fit_anchored(clean, P0, 0.4, T0, n_mc=0)
    print(f'round trip without noise: a0 {f["a0"]*1e3:.1f} (100) i {f["inc"]:.1f} ({np.degrees(inc):.1f}) omega {f["omega"]:.1f} ({np.degrees(om):.1f}) Omega {f["Omega"]:.1f} ({np.degrees(Om):.1f})')
    # noise model: single-star part of the 9-parameter fit plus bootstrapped normalised residuals
    base = orbit._base_design(ep)
    Dm = np.hstack([base, orbit._orbit_design(ep, P0, 0.0, 0.0)])
    b9, _, _ = orbit._wls(Dm, ep.w, ep.sig)
    z = (ep.w - Dm @ b9) / ep.sig
    z *= np.sqrt(len(ep) / (len(ep) - 9))
    star = base @ b9[:5]
    synth = lambda sig_orb: replace(ep, w=star + sig_orb + rng.choice(z, len(ep)) * ep.sig)
    nul_c = [circ(synth(0)) for _ in range(3000)]
    nul_g = [grid(synth(0)) for _ in range(300)]
    dc = np.array([x['d'] for x in nul_c]); dg = np.array([x['d'] for x in nul_g])
    print(f'NULL (no orbit, own noise resampled): circular gain/scale 50/95/99.9 pct {pct(dc,(50,95,99.9))}, max {dc.max():.1f}; exceed {c["d"]:.1f}: {np.mean(dc>=c["d"]):.4f} of {len(dc)}')
    print(f'    recovered a0 from pure noise (circular) 16/50/84 pct: {pct([x["a0"] for x in nul_c])} uas; 99th {np.percentile([x["a0"] for x in nul_c],99):.0f}')
    print(f'    grid search gain/scale 50/95/99 pct {pct(dg,(50,95,99))}, max {dg.max():.1f}; exceed {g["d"]:.1f}: {np.mean(dg>=g["d"]):.4f} of {len(dg)}; a0 16/50/84: {pct([x["a0"] for x in nul_g])}')
    for a_in in (60, 100, 150):
        for e in (0.0, 0.4, 0.75):
            rec, reci, recc, recg, det = [], [], [], [], []
            for k in range(400):
                inc, om, Om, T0 = random_orbit(rng)
                s = synth(orbit_signal(ep, a_in, e, inc, om, Om, T0))
                f = orbit.fit_anchored(s, P0, e, T0, n_mc=0)
                rec.append(f['a0'] * 1e3)
                di = f['inc'] - np.degrees(inc)
                reci.append(di)
                cc = circ(s); recc.append(cc['a0']); det.append(cc['d'])
                if k < 60:
                    recg.append(grid(s)['a0'])
            print(f'INJECT a0 {a_in} e {e:.2f}: recovered at true (e,T0) {pct(rec)} | circular model {pct(recc)} | grid best {pct(recg)} | inclination error 16/50/84 {pct(reci)} deg | circular gain/scale {pct(det)}; above 20: {np.mean(np.array(det)>20):.2f}')


def load_comparison():
    files = sorted(glob.glob(f'{D}/groups/*.parquet'))
    t = pa.concat_tables([pq.read_table(f) for f in files], promote_options='default')
    eps = io.epochs_by_source(t)
    return {s: e for s, e in eps.items() if s != SID and len(e) >= 60 and 8.0 <= e.g_mag <= 10.0}, len(files)


def run_comp():
    eps, nfiles = load_comparison()
    target = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    rng = np.random.default_rng(5)
    rows = []
    for sid, ep in eps.items():
        _, c5, _ = orbit.fit_single(ep)
        c, g, (ps, pp) = circ(ep), grid(ep), pscan(ep)
        inc, om, Om, T0 = random_orbit(rng)
        s = replace(ep, w=ep.w + orbit_signal(ep, 100, 0.4, inc, om, Om, T0))
        fi = orbit.fit_anchored(s, P0, 0.4, T0, n_mc=0)
        ci = circ(s)
        rows.append(dict(source_id=sid, n=len(ep), g=ep.g_mag, sig=np.median(ep.sig) * 1e3, chi2dof=c5 / (len(ep) - 5), scan=orbit.scan_angle_chi2(ep) / c5,
                         d_circ=c['d'], a0_circ=c['a0'], d_grid=g['d'], a0_grid=g['a0'], e_grid=g['e'], d_scan=ps, p_scan=pp,
                         inj_a0=fi['a0'] * 1e3, inj_inc_err=fi['inc'] - np.degrees(inc), inj_d=ci['d'], inj_a0_circ=ci['a0']))
    r = pd.DataFrame(rows).set_index('source_id')
    r.to_csv(f'{D}/comparison_results.csv')
    try:
        r = r.join(pd.read_csv(f'{D}/comparison_gaia.csv').set_index('source_id'))
    except FileNotFoundError:
        pass
    c, g, (ps, pp) = circ(target), grid(target), pscan(target)
    print(f'comparison stars: {len(r)} from {nfiles} row groups')
    print(f'  transits 16/50/84: {pct(r.n)} (target {len(target)}); formal error per transit [uas]: {pct(r.sig)} (target {np.median(target.sig)*1e3:.0f}); single-star chi2/dof: ' + ' / '.join(f'{x:.2f}' for x in np.percentile(r.chi2dof, [16, 50, 84])) + f' (target {orbit.fit_single(target)[1]/(len(target)-5):.2f})')
    sel = [('all', r.n > 0), ('G 8.5-9.3', (r.g > 8.5) & (r.g < 9.3)), ('quiet (chi2/dof < 3)', r.chi2dof < 3)]
    if 'ruwe' in r:
        sel += [('RUWE < 1.2, no binary solution', (r.ruwe < 1.2) & (r.nss == 0)), ('distant (parallax < 1 mas), RUWE < 1.2, no binary solution', (r.parallax < 1) & (r.ruwe < 1.2) & (r.nss == 0))]
    for lab, m in sel:
        q = r[m]
        if not len(q): continue
        print(f'[{lab}: {len(q)} stars]')
        print(f'  circular at 317.3 d: gain/scale 50/90/99 pct {pct(q.d_circ,(50,90,99))}, max {q.d_circ.max():.1f}; >= target {c["d"]:.1f}: {int((q.d_circ>=c["d"]).sum())}')
        print(f'  grid over e, phase:  gain/scale 50/90/99 pct {pct(q.d_grid,(50,90,99))}, max {q.d_grid.max():.1f}; >= target {g["d"]:.1f}: {int((q.d_grid>=g["d"]).sum())}')
        print(f'  period scan 290-345: gain/scale 50/90/99 pct {pct(q.d_scan,(50,90,99))}, max {q.d_scan.max():.1f}; >= target {ps:.1f}: {int((q.d_scan>=ps).sum())}')
        print(f'  a0 with no injection (circular) 16/50/84: {pct(q.a0_circ)} uas; >= target {c["a0"]:.0f}: {int((q.a0_circ>=c["a0"]).sum())}')
        print(f'  after injecting 100 uas (e 0.4): recovered a0 at truth 16/50/84: {pct(q.inj_a0)}; within 30%: {np.mean(np.abs(q.inj_a0-100)<30):.2f}; inclination error: {pct(q.inj_inc_err)} deg; circular gain/scale {pct(q.inj_d)}')
    cols = [k for k in ['n', 'g', 'bp_rp', 'parallax', 'ruwe', 'nss', 'chi2dof', 'scan', 'd_circ', 'a0_circ', 'd_grid', 'd_scan', 'p_scan'] if k in r]
    print(r.sort_values('d_circ', ascending=False).head(12)[cols].round(2).to_string())


def run_robust():
    ep = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    sub = lambda m: replace(ep, t=ep.t[m], w=ep.w[m], sig=ep.sig[m], theta=ep.theta[m], f=ep.f[m], n_ccd=ep.n_ccd[m])
    show = lambda lab, e_: (lambda f: print(f'{lab:38s} n {len(e_):3d} gain/scale {f["dchi2"]:5.1f} a0 {f["a0"]*1e3:4.0f} uas i {f["inc"]:4.0f} Omega {f["Omega"]:4.0f} parallax {f["parallax"]:.3f}'))(orbit.fit_anchored(e_, P0, 0.0, 0.0, n_mc=0))
    show('all transits (circular, 317.3 d)', ep)
    f = orbit.fit_anchored(ep, P0, 0.0, 0.0, n_mc=0)
    Dm = np.hstack([orbit._base_design(ep), orbit._orbit_design(ep, P0, 0.0, 0.0)])
    b9, _, _ = orbit._wls(Dm, ep.w, ep.sig)
    z = (ep.w - Dm @ b9) / ep.sig
    b5, _, _ = orbit._wls(Dm[:, :5], ep.w, ep.sig)
    z5 = (ep.w - Dm[:, :5] @ b5) / ep.sig
    print(f'  normalised residuals: single star rms {z5.std():.2f}, max |z| {np.abs(z5).max():.1f}; with orbit rms {z.std():.2f}, max |z| {np.abs(z).max():.1f}')
    show('without 3 worst single-star residuals', sub(np.abs(z5) < np.sort(np.abs(z5))[-3]))
    show('without transits |z| > 2.5 (single)', sub(np.abs(z5) < 2.5))
    med = np.median(ep.t)
    show('first half in time', sub(ep.t < med)); show('second half in time', sub(ep.t >= med))
    show('even transits', sub(np.arange(len(ep)) % 2 == 0)); show('odd transits', sub(np.arange(len(ep)) % 2 == 1))
    show('transits with all CCDs (n_ccd >= 8)', sub(ep.n_ccd >= 8))
    show('errors floored at 50 uas', replace(ep, sig=np.maximum(ep.sig, 0.05)))
    show('equal weights', replace(ep, sig=np.full(len(ep), np.median(ep.sig))))
    jk = np.array([orbit.fit_anchored(sub(np.arange(len(ep)) != k), P0, 0.0, 0.0, n_mc=0)['a0'] for k in range(len(ep))]) * 1e3
    print(f'  leave-one-out a0 range {jk.min():.0f}-{jk.max():.0f} uas')
    for Pt in (182.6, 365.25, 250, 280, 300, 310, 317.3, 325, 340, 400, 500, 634.6):
        g = orbit.fit_anchored(ep, Pt, 0.0, 0.0, n_mc=0)
        print(f'    circular at P {Pt:6.1f}: gain/scale {g["dchi2"]:5.1f} a0 {g["a0"]*1e3:4.0f} parallax {g["parallax"]:.3f}+-{g["parallax_err"]:.3f}')


def run_predict():
    """If the fitted orbit were real, how would the robustness tests behave? And if there were none?"""
    ep = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    rng = np.random.default_rng(3)
    base = orbit._base_design(ep); od = orbit._orbit_design(ep, P0, 0.0, 0.0)
    Dm = np.hstack([base, od])
    b9, _, _ = orbit._wls(Dm, ep.w, ep.sig)
    z = (ep.w - Dm @ b9) / ep.sig * np.sqrt(len(ep) / (len(ep) - 9))
    sub = lambda e_, m: replace(e_, t=e_.t[m], w=e_.w[m], sig=e_.sig[m], theta=e_.theta[m], f=e_.f[m], n_ccd=e_.n_ccd[m])
    d = lambda e_: orbit.fit_anchored(e_, P0, 0.0, 0.0, n_mc=0)['dchi2']
    med = np.median(ep.t)

    def tests(e_):
        b5, _, _ = orbit._wls(base, e_.w, e_.sig)
        z5 = np.abs((e_.w - base @ b5) / e_.sig)
        return [d(e_), d(sub(e_, ep.t < med)), d(sub(e_, ep.t >= med)), d(sub(e_, z5 < 2.5)), d(sub(e_, z5 < np.sort(z5)[-3]))]
    obs = tests(ep)
    names = ['all', 'first half', 'second half', 'clipped |z|<2.5', 'without worst 3']
    for lab, sig_orb in (('fitted orbit real', od @ b9[5:]), ('no orbit', 0 * ep.w)):
        sim = np.array([tests(replace(ep, w=base @ b9[:5] + sig_orb + rng.choice(z, len(ep)) * ep.sig)) for _ in range(1500)])
        print(f'[{lab}] gain/scale 5/50/95 pct, and fraction of simulations at or below the observed value')
        for k, nm in enumerate(names):
            print(f'   {nm:18s} observed {obs[k]:5.1f} | simulated {pct(sim[:, k], (5, 50, 95))} | P(sim <= obs) {np.mean(sim[:, k] <= obs[k]):.3f}')
        # second half given that the full-data gain is near the observed one
        m = np.abs(sim[:, 0] - obs[0]) < 8
        if m.sum() > 30:
            print(f'   given full-data gain within 8 of observed ({m.sum()} sims): second half {pct(sim[m, 2], (5, 50, 95))}, P(<= obs) {np.mean(sim[m, 2] <= obs[2]):.3f}; first half {pct(sim[m, 1], (5, 50, 95))}')


if __name__ == '__main__':
    {'self': run_self, 'comp': run_comp, 'robust': run_robust, 'predict': run_predict}[sys.argv[1]]()
