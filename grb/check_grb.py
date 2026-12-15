"""Consistency checks of the anchored fits against published orbits (literature values typed from memory)."""
import os, sys, warnings
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = ROOT + '/data/grb'
sys.path.insert(0, ROOT)
import numpy as np, pyarrow.parquet as pq
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
YEAR = 365.25; MJD_REF = 57936.375; R = np.deg2rad
eps = io.epochs_by_source(pq.read_table(f'{S}/grb_epochs.parquet'))


def campbell_fit(ep, P, e, T0, inc, om, Om):
    """a0 free, everything else fixed. Returns chi2, a0, sigma(a0) (unscaled)."""
    A, B, F, G = orbit.campbell_to_thiele_innes(1.0, R(inc), R(om), R(Om))
    col = orbit._orbit_design(ep, P, e, T0) @ np.array([A, B, F, G])
    D = np.column_stack([orbit._base_design(ep), col])
    b, chi2, Dw = orbit._wls(D, ep.w, ep.sig)
    cov = np.linalg.inv(Dw.T @ Dw)
    return chi2, b[5], np.sqrt(cov[5, 5]), b[2]


# ------------------------------------------------------------ B1259-63
ep = eps[5862299960127967488]
P, e, T0 = 1236.724526, 0.86987970, 53071.2447290 + 4 * 1236.724526 - MJD_REF
f = orbit.fit_anchored(ep, P, e, T0, n_mc=0)
print(f'B1259-63: free Thiele-Innes chi2 {f["chi2_orbit"]:.0f} (single {f["chi2_single"]:.0f}), n {len(ep)}')
for lab, inc, om, Om in [('VLBI orientation (i 153.3, Omega 189), star omega 318.67', 153.3, 318.665, 189.0),
                         ('same with Omega+180 (convention check)', 153.3, 318.665, 9.0),
                         ('same with prograde i 26.7', 26.7, 318.665, 189.0)]:
    c, a0, s, plx = campbell_fit(ep, P, e, T0, inc, om, Om)
    print(f'  {lab}: chi2 {c:.0f}, a0 {a0*1e3:.0f}+-{s*1e3:.0f} uas (formal), parallax {plx:.3f}')
# omega fixed to the timing value, i and Omega free
best = min(((campbell_fit(ep, P, e, T0, i, 318.665, O), i, O) for i in np.arange(0, 180.1, 2) for O in np.arange(0, 360, 3)), key=lambda z: z[0][0])
(c, a0, s, plx), i, O = best
print(f'  omega fixed at 318.67, i and Omega free: chi2 {c:.0f} at i {i:.0f} Omega {O:.0f}, a0 {a0*1e3:.0f}+-{s*1e3:.0f} uas')
scale = f['chi2_orbit'] / (len(ep) - 9)
g = [(i, O) for i in np.arange(0, 180.1, 2) for O in np.arange(0, 360, 3) if campbell_fit(ep, P, e, T0, i, 318.665, O)[0] < c + 2.3 * scale]
print(f'    1-sigma region (scaled): i {min(x[0] for x in g):.0f}-{max(x[0] for x in g):.0f}, Omega {min(x[1] for x in g):.0f}-{max(x[1] for x in g):.0f}')
# residual scatter and when the signal sits
D = np.hstack([orbit._base_design(ep), orbit._orbit_design(ep, P, e, T0)])
b, _, _ = orbit._wls(D, ep.w, ep.sig); res = ep.w - D @ b
yr = ep.t / YEAR + 2017.5
print(f'  residual rms {res.std()*1e3:.0f} uas (median formal {np.median(ep.sig)*1e3:.0f}); periastron 2017.72; transits within +-60 d of periastron: {int((np.abs(ep.t - T0) < 60).sum())}, within +-150 d: {int((np.abs(ep.t - T0) < 150).sum())}')
for lo, hi in [(2014.5, 2016.5), (2016.5, 2017.5), (2017.5, 2018.0), (2018.0, 2020.1)]:
    m = (yr >= lo) & (yr < hi)
    print(f'    {lo}-{hi}: n {m.sum():3d}  rms residual {res[m].std()*1e3:4.0f} uas  chi2 {((res[m]/ep.sig[m])**2).sum():.0f}')

# ------------------------------------------------------------ HESS J0632+057
ep = eps[3131822364779745536]
print('\nHESS J0632+057')
b5, c5, _ = orbit.fit_single(ep)
Px = 317.3; T_X = 54857.0 - MJD_REF
print('  chi2 vs periastron phase (X-ray phase: 0 at MJD 54857, P 317.3 fixed); rows: e, columns: phase 0.0..0.95 step 0.05')
phs = np.arange(0, 1, 0.05)
for e in (0.3, 0.64, 0.83):
    row = [orbit.fit_anchored(ep, Px, e, T_X + ph * Px, n_mc=0) for ph in phs]
    j = int(np.argmin([r['chi2_orbit'] for r in row]))
    print(f'   e {e:.2f}: ' + ' '.join(f'{r["chi2_orbit"]:.0f}' for r in row) + f' | best phase {phs[j]:.2f}: a0 {row[j]["a0"]*1e3:.0f} uas i {row[j]["inc"]:.0f} omega {row[j]["omega"]:.0f} (or {(row[j]["omega"]+180)%360:.0f}) Omega {row[j]["Omega"]:.0f}')
for lab, P, e, ph, om in [('Casares+2012 (P 321, e 0.83, periastron phase 0.967, omega 129)', 321.0, 0.83, 0.967, 129.0),
                          ('Moritani+2018 (P 313, e 0.64, periastron phase 0.663, omega 271)', 313.0, 0.64, 0.663, 271.0)]:
    # phase defined with that paper's own period from MJD 54857; bring the periastron into the Gaia span
    T0 = 54857.0 + ph * P - MJD_REF; T0 += round(-T0 / P) * P
    g = orbit.fit_anchored(ep, P, e, T0)
    print(f'  {lab}:\n    Thiele-Innes free: chi2 {g["chi2_orbit"]:.0f} (single {c5:.0f}), a0 {g["a0"]*1e3:.0f} uas ({g["a0_p16"]*1e3:.0f}-{g["a0_p84"]*1e3:.0f}), i {g["inc"]:.0f} ({g["inc_p16"]:.0f}-{g["inc_p84"]:.0f}), omega {g["omega"]:.0f} or {(g["omega"]+180)%360:.0f} vs published {om:.0f}, parallax {g["parallax"]:.3f}+-{g["parallax_err"]:.3f}')
    a1 = g['a0'] / (g['parallax'] + 0.0613)
    K = 29.7847 * a1 * np.sin(R(g['inc'])) / (P / YEAR * np.sqrt(1 - e * e))
    print(f'    implied K1 {K:.1f} km/s; implied companion mass for M_star 13 / 16 / 19: ' + ' / '.join(
        f'{next(m2 for m2 in np.arange(0.3, 30, 0.01) if m2**3/(m1+m2)**2 >= a1**3/(P/YEAR)**2):.1f}' for m1 in (13, 16, 19)))
# parallax-orbit degeneracy at 317 d
D = np.hstack([orbit._base_design(ep), orbit._orbit_design(ep, Px, 0.0, 0.0)]) / ep.sig[:, None]
cov = np.linalg.inv(D.T @ D); cor = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
print(f'  correlation of parallax with the four orbit constants at P 317 (circular): {np.round(cor[2, 5:9], 2)}; sigma of orbit constants {np.round(np.sqrt(np.diag(cov))[5:9]*1e3*np.sqrt(c5/80), 0)} uas (scaled)')
D5 = orbit._base_design(ep) / ep.sig[:, None]; c5cov = np.linalg.inv(D5.T @ D5)
print(f'  parallax error inflation from adding the orbit: x{np.sqrt(cov[2,2]/c5cov[2,2]):.2f}')
