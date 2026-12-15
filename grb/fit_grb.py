"""Anchored fits of the two gamma-ray binaries on external ephemerides."""
import os, sys, warnings
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = ROOT + '/data/grb'
sys.path.insert(0, ROOT)
import numpy as np, pyarrow.parquet as pq
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
YEAR = 365.25
MJD_REF = 57936.375  # J2017.5
AU_LTS = 499.004784
eps = io.epochs_by_source(pq.read_table(f'{S}/grb_epochs.parquet'))
rng = np.random.default_rng(1)


def blind(ep, name, lo=40, hi=2500):
    span = ep.t.max() - ep.t.min()
    periods = 1.0 / np.arange(1.0 / hi, 1.0 / lo, 0.1 / span)
    b, c5, _ = orbit.fit_single(ep)
    pg = orbit.circular_periodogram(ep, periods)
    o = np.argsort(pg)[:1]
    # top distinct peaks
    loc = [i for i in range(1, len(pg) - 1) if pg[i] < pg[i - 1] and pg[i] < pg[i + 1]]
    loc = sorted(loc, key=lambda i: pg[i])[:5]
    print(f'  blind circular periodogram ({len(periods)} periods {lo}-{hi} d): chi2 single {c5:.0f}; best peaks P[d]/chi2: ' + ', '.join(f'{periods[i]:.0f}/{pg[i]:.0f}' for i in loc))
    print(f'  scan-angle artefact model chi2: {orbit.scan_angle_chi2(ep):.0f} (6 extra parameters; circular orbit has 4)')
    return c5


def report(f, bias, label):
    plx = f['parallax'] - bias
    print(f'  {label}: n {f["n"]} chi2 {f["chi2_single"]:.0f} -> {f["chi2_orbit"]:.0f} (dchi2/scale {f["dchi2"]:.1f}, scale {f["scale"]:.2f}, TI stat {f["ti_stat"]:.1f})')
    print(f'    a0 {f["a0"]*1e3:.0f} uas ({f["a0_p16"]*1e3:.0f}-{f["a0_p84"]*1e3:.0f}) | i {f["inc"]:.1f} ({f["inc_p16"]:.1f}-{f["inc_p84"]:.1f}) | omega {f["omega"]:.1f} | Omega {f["Omega"]:.1f} | parallax {f["parallax"]:.3f}+-{f["parallax_err"]:.3f} (bias-corrected {plx:.3f})')


# ---------------------------------------------------------------- PSR B1259-63
ep = eps[5862299960127967488]; bias = -0.0590
print('PSR B1259-63 / LS 2883')
c5 = blind(ep, 'B1259')
P, e, T0mjd, om_psr, x = 1236.724526, 0.86987970, 53071.2447290, 138.665013, 1296.27448
T0 = T0mjd + 4 * P - MJD_REF
f = orbit.fit_anchored(ep, P, e, T0)
report(f, bias, 'anchored on pulsar timing (P, e, T0 fixed; omega free)')
print(f'    pulsar omega {om_psr:.1f} -> star omega should be {om_psr+180:.1f} (mod 180: {om_psr:.1f}); fitted omega mod 180: {f["omega"] % 180:.1f}')
# false alarm: same e, random P and T0
d = []
for _ in range(400):
    Pr = rng.uniform(500, 1900); Tr = rng.uniform(0, Pr)
    if abs(Pr / P - 1) < 0.15: continue
    d.append(orbit.fit_anchored(ep, Pr, e, Tr, n_mc=0)['dchi2'])
d = np.array(d)
print(f'    false-alarm: dchi2 at unrelated (P,T0), same e: median {np.median(d):.1f}, 99th pct {np.percentile(d,99):.1f}, max {d.max():.1f}  vs  {f["dchi2"]:.1f} at the pulsar ephemeris')
# nearby T0 / e sensitivity: is the pulsar ephemeris a local optimum?
for de, dT in [(0, 0), (-0.1, 0), (0.05, 0), (0, -60), (0, 60), (0, 300), (0, 618)]:
    g = orbit.fit_anchored(ep, P, e + de, T0 + dT, n_mc=0)
    print(f'      e {e+de:.2f} T0 shift {dT:+4d} d: chi2 {g["chi2_orbit"]:.0f} a0 {g["a0"]*1e3:.0f} uas i {g["inc"]:.0f}')
# masses
si, a0, plx = f['sin_i_samples'], f['a0_samples'], f['parallax_samples'] - bias
for lab, pl in (('bias-corrected parallax', plx), ('raw parallax', f['parallax_samples'])):
    a_star = a0 / pl; a_psr = x / AU_LTS / si
    mtot = (a_star + a_psr) ** 3 / (P / YEAR) ** 2
    mns = mtot * a_star / (a_star + a_psr); mstar = mtot - mns
    pc = lambda v: '%.2f (%.2f-%.2f)' % tuple(np.percentile(v, [50, 16, 84]))
    print(f'    [{lab}] a_star {pc(a_star)} AU | a_psr {pc(a_psr)} AU | M_NS {pc(mns)} | M_star {pc(mstar)} | distance {pc(1/pl)} kpc')

# ---------------------------------------------------------------- HESS J0632+057
ep = eps[3131822364779745536]; bias = -0.0613
print('\nHESS J0632+057 / HD 259440')
c5 = blind(ep, 'J0632')
best = None; rows = []
for P in np.arange(308, 326.1, 1.0):
    for e in np.arange(0.0, 0.91, 0.05):
        for ph in np.arange(0, 1, 0.025):
            g = orbit.fit_anchored(ep, P, e, ph * P, n_mc=0)
            rows.append((P, e, ph, g['chi2_orbit'], g['a0'], g['inc'], g['parallax']))
            if best is None or g['chi2_orbit'] < best[3]: best = rows[-1]
r = np.array(rows)
print(f'  grid P 308-326, e 0-0.9, all phases ({len(r)} fits): chi2 single {c5:.0f}, best {best[3]:.0f} at P {best[0]:.0f} e {best[1]:.2f} phase {best[2]:.2f}: a0 {best[4]*1e3:.0f} uas, i {best[5]:.0f}, parallax {best[6]:.3f}')
scale = best[3] / (len(ep) - 12)
ok = r[:, 3] < best[3] + 4.0 * max(scale, 1)
print(f'  within dchi2 < 4 (scaled) of best: a0 {r[ok,4].min()*1e3:.0f}-{r[ok,4].max()*1e3:.0f} uas, e {r[ok,1].min():.2f}-{r[ok,1].max():.2f}, parallax {r[ok,6].min():.3f}-{r[ok,6].max():.3f}')
for e in (0.0, 0.4, 0.64, 0.83):
    m = np.isclose(r[:, 1], e, atol=0.03) if e not in (0.64, 0.83) else np.isclose(r[:, 1], round(e / 0.05) * 0.05)
    j = np.argmin(r[m, 3]); rr = r[m][j]
    print(f'    e~{e:.2f}: best chi2 {rr[3]:.0f} at P {rr[0]:.0f} phase {rr[2]:.2f}: a0 {rr[4]*1e3:.0f} uas i {rr[5]:.0f}')
f = orbit.fit_anchored(ep, best[0], best[1], best[2] * best[0])
report(f, bias, 'best grid point (errors conditional on P,e,T0)')
# false alarm: the same grid search at unrelated periods
d = []
for P0 in rng.uniform(120, 900, 60):
    if abs(P0 / 317 - 1) < 0.2 or abs(P0 / 365.25 - 1) < 0.08: continue
    b = min(orbit.fit_anchored(ep, P0, e, ph * P0, n_mc=0)['chi2_orbit'] for e in np.arange(0, 0.91, 0.15) for ph in np.arange(0, 1, 0.05))
    d.append(c5 - b)
d = np.array(d)
print(f'  false-alarm: chi2 gain from the same (e, phase) search at {len(d)} unrelated periods: median {np.median(d):.0f}, 90th pct {np.percentile(d,90):.0f}, max {d.max():.0f}  vs  {c5-best[3]:.0f} near 317 d')
# expected sizes
plx = best[6] - bias
for m2 in (1.4, 3, 5, 10):
    for m1 in (13, 19):
        a = ((m1 + m2) * (317.3 / YEAR) ** 2) ** (1 / 3); a1 = a * m2 / (m1 + m2)
        print(f'    expected a0 for M_star {m1} + companion {m2}: {a1*plx*1e3:.0f} uas (parallax {plx:.3f})', end='' if m1 == 13 else '\n')
