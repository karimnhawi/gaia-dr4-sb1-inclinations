"""HESS J0632+057: Gaia DR4 epoch astrometry fitted at the published spectroscopic orbits.

Orbit values are Table 2 of Matchett & van Soelen (2025, MNRAS 536, 166; arXiv:2411.12499), which refits
Casares+2012 (C12) and Moritani+2018 (M18) and adds SALT data, all at P = 317.3 d
(Adams+2021). Phase zero is HJD 2454857.5.
"""
import sys, warnings
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT)
import numpy as np, pyarrow.parquet as pq
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
YEAR = 365.25
MJD_REF = 57936.375          # J2017.5, the code's time zero
P = 317.3
PHASE0_MJD = 54857.0
BIAS = -0.0613               # DR4 tentative parallax bias for this source
SID = 3131822364779745536
#        name            T_peri(BJD)  e     omega   K1    asini_AU  err
SOL = [('C12',           2455488.8,  0.83, 128.5, 22.1, 0.364, 0.121),
       ('M18',           2454405.4,  0.76, 255.5,  7.5, 0.142, 0.118),
       ('SALT+M18',      2455042.2,  0.75, 274.0,  7.3, 0.142, 0.090),
       ('SALT+C12 Ha',   2454989.8,  0.40, 247.3,  6.9, 0.185, 0.021)]


def m2_from_a1(a1, m1, P=P):
    """Companion mass from the star's orbit size a1 [AU] and its mass m1."""
    m2 = np.full_like(np.atleast_1d(a1), 1.5, dtype=float)
    for _ in range(60):
        m2 = np.atleast_1d(a1) * ((m1 + m2) ** 2 / (P / YEAR) ** 2) ** (1 / 3)
    return m2


if __name__ == '__main__':
    ep = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
    _, c5, _ = orbit.fit_single(ep)
    print(f'n {len(ep)}  single-star chi2 {c5:.1f}')
    # full (e, phase) map at the fixed X-ray period
    es = np.arange(0, 0.91, 0.05); phs = np.arange(0, 1, 0.0125)
    grid = np.array([[orbit.fit_anchored(ep, P, e, PHASE0_MJD - MJD_REF + ph * P, n_mc=0)['chi2_orbit'] for ph in phs] for e in es])
    ie, ip = np.unravel_index(grid.argmin(), grid.shape)
    cbest = grid[ie, ip]; scale = cbest / (len(ep) - 12)
    print(f'P fixed {P}: best chi2 {cbest:.1f} at e {es[ie]:.2f} phase {phs[ip]:.3f} (scale {scale:.2f}); gain over single star {c5-cbest:.1f}')
    print('  chi2 minimum over e, by periastron phase: ' + ' '.join(f'{phs[j]:.2f}:{grid[:, j].min():.0f}' for j in range(0, len(phs), 8)))
    print('  chi2 minimum over phase, by e:            ' + ' '.join(f'{es[j]:.2f}:{grid[j].min():.0f}' for j in range(0, len(es), 2)))
    f = orbit.fit_anchored(ep, P, es[ie], PHASE0_MJD - MJD_REF + phs[ip] * P)
    print(f'  best point: a0 {f["a0"]*1e3:.0f} uas ({f["a0_p16"]*1e3:.0f}-{f["a0_p84"]*1e3:.0f}) i {f["inc"]:.0f} ({f["inc_p16"]:.0f}-{f["inc_p84"]:.0f}) omega {f["omega"]:.0f} Omega {f["Omega"]:.0f}')
    print()
    for name, tper, e, om, K1, asini, asini_err in SOL:
        ph = ((tper - 2400000.5 - PHASE0_MJD) / P) % 1
        f = orbit.fit_anchored(ep, P, e, tper - 2400000.5 - MJD_REF, n_mc=4000)
        plx = f['parallax_samples'] - BIAS
        a1 = f['a0_samples'] / plx
        a1s = a1 * f['sin_i_samples']
        q = lambda v: '%.3f (%.3f-%.3f)' % tuple(np.percentile(v, [50, 16, 84]))
        dom = (f['omega'] - om + 90) % 180 - 90
        print(f'{name:12s} phase {ph:.3f} e {e:.2f}: chi2 {f["chi2_orbit"]:.1f} (best+{f["chi2_orbit"]-cbest:.1f}; dchi2/scale {f["dchi2"]:.1f})')
        print(f'    a0 {f["a0"]*1e3:.0f} uas ({f["a0_p16"]*1e3:.0f}-{f["a0_p84"]*1e3:.0f}) | i {f["inc"]:.1f} ({f["inc_p16"]:.1f}-{f["inc_p84"]:.1f}) | Omega {f["Omega"]:.0f} | parallax {f["parallax"]:.3f}+-{f["parallax_err"]:.3f}')
        print(f'    omega fitted {f["omega"]:.0f} (or {(f["omega"]+180)%360:.0f}) vs published {om:.1f}: difference {dom:+.0f} deg')
        print(f'    a1 sin i from Gaia {q(a1s)} AU vs velocities {asini:.3f}+-{asini_err:.3f} AU;  a1 {q(a1)} AU')
        print('    companion mass: ' + ' | '.join(f'M_Be {m1}: ' + q(m2_from_a1(a1, m1)) for m1 in (13.2, 16.0, 19.0)))
