"""HESS J0632+057: joint fit of Gaia DR4 epoch astrometry and SALT velocities (nested sampling).

  joint.py gaia       astrometry only, period prior from X-rays
  joint.py cc         astrometry + SALT absorption-line (cross-correlation) velocities
  joint.py voigt      astrometry + SALT Balmer emission-wing velocities
  joint.py rv_cc / rv_voigt   velocities alone (for the consistency check)
  joint.py null       single star, astrometry only (evidence baseline)

The companion is assumed dark, so the photocentre follows the Be star. Positions and proper
motions (astrometry) and the systemic velocity are marginalised analytically.
Velocities: Table 1 of Matchett & van Soelen (2024, arXiv:2411.12499).
"""
import os, sys, time, warnings
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT)
import numpy as np, pyarrow.parquet as pq, dynesty
from scipy.stats import norm
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
YEAR = 365.25
MJD_REF = 57936.375
SID = 3131822364779745536
BIAS = float(os.environ.get('JOINT_BIAS', -0.0613))      # DR4 tentative parallax bias for this source [mas]
P_X, P_XERR = 317.3, float(os.environ.get('JOINT_PERR', 0.7))  # Adams et al. 2021
TAG = os.environ.get('JOINT_TAG', '')                    # suffix for sensitivity runs
PHASE0_MJD = 54857.0      # X-ray phase zero (HJD 2454857.5)
#        BJD            Balmer wings      cross-correlation
SALT = np.array([
    [2459191.4631, 40.2, 0.3, 43.8, 1.8], [2459209.4354, 40.0, 0.3, 44.6, 2.0], [2459226.4149, 38.2, 0.3, 42.2, 2.1],
    [2459243.3574, 38.7, 0.3, 42.4, 1.9], [2459264.3257, 38.3, 0.4, 40.3, 2.1], [2459534.5192, 40.1, 0.3, 46.1, 2.1],
    [2459598.3477, 36.0, 0.4, 39.3, 1.8], [2459629.3266, 34.9, 0.3, 38.4, 1.8], [2459891.5433, 37.0, 0.4, 40.3, 2.0],
    [2459901.5435, 38.0, 0.4, 40.2, 1.9], [2459913.4921, 36.2, 0.5, 39.6, 2.8], [2459915.4826, 36.4, 0.4, 38.1, 1.8],
    [2459935.4242, 35.7, 0.4, 38.8, 2.1], [2459939.4187, 35.7, 0.4, 37.7, 1.8], [2459941.4088, 34.7, 0.4, 37.4, 1.6],
    [2459943.4068, 34.1, 0.4, 35.5, 2.3], [2459945.4004, 34.7, 0.4, 36.7, 2.4], [2459947.4081, 34.7, 0.4, 35.4, 2.2],
    [2459953.3960, 33.7, 0.4, 37.1, 1.8], [2459964.4012, 33.0, 0.4, 35.8, 1.9], [2459974.3705, 31.5, 0.3, 35.8, 2.0],
    [2459984.3359, 31.0, 0.4, 33.9, 1.9], [2459994.3370, 30.6, 0.4, 33.5, 2.0], [2460015.2748, 29.5, 0.4, 32.4, 1.8]])

mode = sys.argv[1] if len(sys.argv) > 1 else 'gaia'
use_ast = not mode.startswith('rv_')
rv_kind = {'cc': 'cc', 'voigt': 'voigt', 'rv_cc': 'cc', 'rv_voigt': 'voigt'}.get(mode)
ep = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
sn, cs = np.sin(ep.theta), np.cos(ep.theta)
B4 = np.column_stack([sn, cs, ep.t / YEAR * sn, ep.t / YEAR * cs])
if rv_kind:
    t_rv = SALT[:, 0] - 2400000.5 - MJD_REF
    v_rv, e_rv = (SALT[:, 1], SALT[:, 2]) if rv_kind == 'voigt' else (SALT[:, 3], SALT[:, 4])

# parameters: P, e, phase, omega, Omega, cos i, a1 [AU], parallax [mas], ln jitter_ast [mas], ln jitter_rv [km/s]
NAMES = ['P', 'e', 'phase', 'omega', 'Omega', 'cosi', 'a1', 'plx', 'ln_sa', 'ln_sv']
LN_SA = (np.log(1e-3), np.log(0.3)); LN_SV = (np.log(0.05), np.log(20.0))


def prior(u):
    x = np.empty(10)
    x[0] = norm.ppf(u[0], P_X, P_XERR)
    x[1] = 0.95 * u[1]
    x[2] = u[2]
    x[3] = 2 * np.pi * u[3]
    x[4] = (2 * np.pi if rv_kind else np.pi) * u[4]
    x[5] = 2 * u[5] - 1
    x[6] = 1.5 * u[6]
    x[7] = 0.2 + 0.5 * u[7]
    x[8] = LN_SA[0] + (LN_SA[1] - LN_SA[0]) * u[8]
    x[9] = LN_SV[0] + (LN_SV[1] - LN_SV[0]) * u[9]
    return x


def loglike_ast(P, e, T0, om, Om, inc, a1, plx, ln_sa, orbit_on=True):
    r = ep.w - ep.f * plx
    if orbit_on:
        a0 = a1 * (plx - BIAS)
        A, B, F, G = orbit.campbell_to_thiele_innes(a0, inc, om, Om)
        X, Y, _ = orbit.xy(ep.t, P, e, T0)
        r = r - (B * X + G * Y) * sn - (A * X + F * Y) * cs
    var = ep.sig ** 2 + np.exp(2 * ln_sa)
    Bw = B4 / var[:, None]
    N = B4.T @ Bw; b = Bw.T @ r
    chi2 = r @ (r / var) - b @ np.linalg.solve(N, b)
    return -0.5 * (chi2 + np.log(var).sum() + np.linalg.slogdet(N)[1])


def rv_curve(t, P, e, T0, om, K):
    E = orbit.kepler_E(2 * np.pi * (t - T0) / P, e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return K * (np.cos(nu + om) + e * np.cos(om))


def k1_of(P, e, inc, a1):
    return orbit.K_CONST * a1 * np.sin(inc) / (P * np.sqrt(1 - e * e))


def loglike_rv(P, e, T0, om, inc, a1, ln_sv):
    r = v_rv - rv_curve(t_rv, P, e, T0, om, k1_of(P, e, inc, a1))
    wt = 1.0 / (e_rv ** 2 + np.exp(2 * ln_sv))
    chi2 = (wt * r * r).sum() - (wt * r).sum() ** 2 / wt.sum()
    return -0.5 * (chi2 - np.log(wt).sum() + np.log(wt.sum()))


def loglike(x):
    P, e, ph, om, Om, ci, a1, plx, ln_sa, ln_sv = x
    inc = np.arccos(ci); T0 = ph * P
    ll = 0.0
    if mode == 'null':
        return loglike_ast(P, e, T0, om, Om, inc, a1, plx, ln_sa, orbit_on=False)
    if use_ast:
        ll += loglike_ast(P, e, T0, om, Om, inc, a1, plx, ln_sa)
    if rv_kind:
        ll += loglike_rv(P, e, T0, om, inc, a1, ln_sv)
    return ll if np.isfinite(ll) else -1e300


def m2_from_a1(a1, m1, P):
    m2 = np.full_like(a1, 1.5)
    for _ in range(80):
        m2 = a1 * ((m1 + m2) ** 2 / (P / YEAR) ** 2) ** (1 / 3)
    return m2


if __name__ == '__main__':
    t0 = time.time()
    s = dynesty.NestedSampler(loglike, prior, 10, nlive=int(sys.argv[2]) if len(sys.argv) > 2 else 600, periodic=[2, 3, 4], sample='rwalk', bound='multi',
                              rstate=np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 1))
    s.run_nested(dlogz=0.1, print_progress=False)
    res = s.results
    x = res.samples_equal(rstate=np.random.default_rng(2))
    P, e, ph, om, Om, ci, a1, plx, ln_sa, ln_sv = x.T
    inc = np.degrees(np.arccos(ci)); rng = np.random.default_rng(4)
    m1 = rng.uniform(13.2, 19.0, len(x))
    d = dict(P=P, e=e, phase_x=((ph * P + MJD_REF - PHASE0_MJD) / P) % 1, omega=np.degrees(om), Omega=np.degrees(Om), inc=inc, a1=a1,
             a1sini=a1 * np.sin(np.radians(inc)), a0_uas=a1 * (plx - BIAS) * 1e3, plx=plx, dist_kpc=1 / (plx - BIAS), K1=k1_of(P, e, np.radians(inc), a1),
             m2=m2_from_a1(a1, m1, P), m1=m1, jit_ast_uas=np.exp(ln_sa) * 1e3, jit_rv=np.exp(ln_sv))
    np.savez(f'{D}/joint_{mode}{TAG}.npz', logz=res.logz[-1], logzerr=res.logzerr[-1], **d)
    print(f'[{mode}{TAG}] logZ {res.logz[-1]:.2f} +- {res.logzerr[-1]:.2f}; {res.niter} iterations, {int(np.sum(res.ncall))} likelihood calls, {len(x)} samples, {time.time()-t0:.0f} s', flush=True)
    skip = {'null': set(d) - {'plx', 'jit_ast_uas'}, 'gaia': {'jit_rv'}}.get(mode, set())
    if not use_ast: skip = {'Omega', 'inc', 'a1', 'a0_uas', 'plx', 'dist_kpc', 'm2', 'm1', 'jit_ast_uas'}
    for k, v in d.items():
        if k in skip: continue
        q = np.percentile(v, [2.5, 16, 50, 84, 97.5])
        print(f'   {k:12s} median {q[2]:8.3f}   68%: {q[1]:8.3f} - {q[3]:8.3f}   95%: {q[0]:8.3f} - {q[4]:8.3f}')
    if mode != 'null' and use_ast:
        print(f'   P(m2 > 3) {np.mean(d["m2"]>3):.3f}  P(m2 > 5) {np.mean(d["m2"]>5):.4f}  P(m2 < 1.0) {np.mean(d["m2"]<1.0):.3f}; P(|i-90| < 15) {np.mean(np.abs(inc-90)<15):.3f}')
        h, edges = np.histogram(d['phase_x'], bins=10, range=(0, 1))
        print('   periastron phase (X-ray convention) histogram: ' + ' '.join(f'{a:.1f}:{b/len(x):.2f}' for a, b in zip(edges[:-1], h)))
        h, edges = np.histogram(e, bins=5, range=(0, 0.95))
        print('   eccentricity histogram: ' + ' '.join(f'{a:.2f}:{b/len(x):.2f}' for a, b in zip(edges[:-1], h)))
