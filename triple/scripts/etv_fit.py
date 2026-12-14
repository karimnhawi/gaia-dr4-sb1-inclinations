#!/usr/bin/env python
"""Compare the measured eclipse times with the light-travel-time (LTTE) and N-body predictions.

Models for T_obs(n) (n = half-cycle number), each with a free linear ephemeris (T0, P_half) solved by WLS:
  M0  linear only
  M1  linear + Keplerian LTTE predicted from the RV orbit (amplitude fixed by M_A / M_B)
  M2  linear + N-body dynamics only (no light time)
  M3  linear + N-body with light time (coplanar inner/outer orbits)   <- physical prediction, no free amplitude
  M1s linear + s * LTTE, s free (measures K_B / K_A = M_A / M_B)
Predictions are evaluated for draws from the RV posterior x priors M_A ~ N(1.30, 0.10), i_out ~ N(80.5, 0.7).

Usage: python etv_fit.py eclipse_times.csv rv_post.npz OUTDIR [n_draws] [sets] [mutual_incl_deg]
"""
import os, sys, json, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebmodel as eb
import etv_nbody as nb

ECL, POST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NDRAW = int(sys.argv[4]) if len(sys.argv) > 4 else 200
SETS = sys.argv[5].split(',') if len(sys.argv) > 5 else ['spoc67', 'cut92', 'cut94']
IMUT = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
ALIAS = int(sys.argv[7]) if len(sys.argv) > 7 else 0      # half-cycle shift applied to the 2025 sectors (cycle-count alias)
TAG = f'imut{IMUT:.0f}_alias{ALIAS:+d}_' + '-'.join(SETS)
os.makedirs(OUT, exist_ok=True)
rows = [r for r in csv.DictReader(open(ECL)) if r['set'] in SETS and r['at_bound'] == 'False']
t_obs = np.array([float(r['T']) for r in rows])
e_obs = np.array([float(r['T_err']) for r in rows])
n_half = np.array([int(r['n_half']) for r in rows])
sset = np.array([r['set'] for r in rows])
o = np.argsort(t_obs)
t_obs, e_obs, n_half, sset = t_obs[o], e_obs[o], n_half[o], sset[o]
n_half = n_half + ALIAS * (t_obs > 3500)
# the three sectors' half-cycle numbers must share one origin: map via the linear ephemeris used for T_pred
print('eclipses used:', {s: int(np.sum(sset == s)) for s in SETS}, flush=True)

windows = []
for s in SETS:
    tt = t_obs[sset == s]
    windows.append((tt.min() - 0.3, tt.max() + 0.3))
windows = sorted(windows)


def wls_lin(y, w, extra=None):
    """weighted fit of y = a + b n (+ s * extra); returns params, chi2, residual"""
    cols = [np.ones_like(y), n_half.astype(float)]
    if extra is not None:
        cols.append(extra)
    A = np.vstack(cols).T
    Aw = A * w[:, None]
    p = np.linalg.solve(A.T @ Aw, Aw.T @ y)
    r = y - A @ p
    return p, float(np.sum(r ** 2 * w)), r


w = 1 / e_obs ** 2
P_half0 = np.polyfit(n_half, t_obs, 1)[0]
p0, chi0, r0 = wls_lin(t_obs, w)
print(f'M0 linear: P_in {2 * p0[1]:.7f}  chi2 {chi0:.1f} / {len(t_obs) - 2}', flush=True)

post = np.load(POST)
rng = np.random.default_rng(7)
idx = rng.choice(len(post['P']), NDRAW, replace=False)
mA_d = rng.normal(1.30, 0.10, NDRAW)
inc_d = rng.normal(80.5, 0.7, NDRAW)
out = []
for j, k in enumerate(idx):
    P, e, K, om, Tp = post['P'][k], post['e'][k], post['K'][k], post['om'][k], post['Tp'][k]
    fm = 1.0361e-7 * (1 - e ** 2) ** 1.5 * K ** 3 * P
    mA, inc = mA_d[j], inc_d[j]
    mB = float(nb.companion_mass(fm, mA, inc))
    ratio = mA / mB
    ltte = eb.ltte_pair(t_obs, P, e, K, om, Tp, ratio)
    _, chi1, r1 = wls_lin(t_obs - ltte, w)
    ps, chis, _ = wls_lin(t_obs, w, extra=ltte / ratio)     # s * LTTE_F-star-scaled -> s = M_A/M_B
    # N-body: inner pair equal masses, coplanar (or mutual inclination IMUT via the node), P_in from M0
    P_in = 2 * p0[1]
    Om_in = 0.0
    i_in = inc
    if IMUT > 0:
        # keep the inner sky inclination at the outer value and tilt by rotating the node: cos(imut) = cos i1 cos i2 + sin i1 sin i2 cos(dOm)
        c = (np.cos(np.radians(IMUT)) - np.cos(np.radians(inc)) ** 2) / np.sin(np.radians(inc)) ** 2
        Om_in = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
    t_ref = windows[0][0] - 1.0
    # inner mean longitude so that a conjunction falls on the first observed eclipse (star 2 in front at l = Om + 270 deg)
    lam = np.radians(Om_in + 270.0) - 2 * np.pi * (t_obs[0] - t_ref) / P_in
    def match(tm):
        ii = np.searchsorted(tm, t_obs)
        ii = np.clip(ii, 1, len(tm) - 1)
        left, right = tm[ii - 1], tm[ii]
        pick = np.where(np.abs(t_obs - left) < np.abs(t_obs - right), left, right)
        return pick
    try:
        for it in range(2):   # iterate the osculating P_in so that the model's mean period matches the data
            lam = np.radians(Om_in + 270.0) - 2 * np.pi * (t_obs[0] - t_ref) / P_in
            tg, tl, zz = nb.model_times(windows, P_in, mA, mB / 2, mB / 2, P, e, om, Tp, inc, i_in=i_in, Om_in=Om_in, lam_in=lam)
            ml = match(tl)
            slope = np.polyfit(n_half, ml, 1)[0]
            if it == 0:
                P_in = P_in * p0[1] / slope
    except Exception as ex:
        print('nbody fail', ex)
        continue
    mg, ml = match(tg), match(tl)
    # model "delays" relative to a straight line in n: residual after removing the model's own linear part
    dl = ml - np.polyval(np.polyfit(n_half, ml, 1), n_half)
    dg = mg - np.polyval(np.polyfit(n_half, mg, 1), n_half)
    _, chi3, r3 = wls_lin(t_obs - dl, w)
    _, chi2_, _ = wls_lin(t_obs - dg, w)
    ps3, chi3s, _ = wls_lin(t_obs, w, extra=dl)
    out.append(dict(P=P, e=e, K=K, om=om, Tp=Tp, mA=mA, inc=inc, mB=mB, ratio=ratio, chi_M1=chi1, s_M1=ps[2], chi_M1s=chis,
                    chi_M2=chi2_, chi_M3=chi3, s_M3=ps3[2], chi_M3s=chi3s, maxdiff_match_min=float(np.max(np.abs(ml - t_obs)) * 1440), P_in_osc=P_in, Om_in=Om_in))
    if j % 20 == 0:
        print(j, {k2: round(float(v), 3) for k2, v in out[-1].items()}, flush=True)
    if j == 0 or chi3 <= min(o_['chi_M3'] for o_ in out):
        np.savez(f'{OUT}/etv_best_{TAG}.npz', t=t_obs, n=n_half, set=sset, e=e_obs, ltte=ltte, dl=dl, dg=dg, k=k, mA=mA, inc=inc, mB=mB, P_in=P_in, Om_in=Om_in)

keys = list(out[0].keys())
arr = {k2: np.array([o_[k2] for o_ in out]) for k2 in keys}
np.savez(f'{OUT}/etv_draws_{TAG}.npz', **arr)
q = lambda x: [round(float(np.percentile(x, p)), 3) for p in (5, 16, 50, 84, 95)]
summ = dict(n_eclipses=int(len(t_obs)), sets=SETS, imut=IMUT, chi2_M0=chi0, dof_M0=int(len(t_obs) - 2),
            chi2_M1=q(arr['chi_M1']), chi2_M2=q(arr['chi_M2']), chi2_M3=q(arr['chi_M3']), chi2_M1s=q(arr['chi_M1s']), chi2_M3s=q(arr['chi_M3s']),
            s_M1=q(arr['s_M1']), s_M3=q(arr['s_M3']), ratio_pred=q(arr['ratio']), mB=q(arr['mB']),
            best_chi2_M3=float(arr['chi_M3'].min()), best_chi2_M1=float(arr['chi_M1'].min()))
wt = np.exp(-0.5 * (arr['chi_M3'] - arr['chi_M3'].min()))
summ['ESS_M3'] = float(wt.sum() ** 2 / np.sum(wt ** 2))
for k2 in ('ratio', 'mA', 'mB', 'Tp', 'P', 'e', 'K', 'om', 'inc'):
    x = arr[k2]; o2 = np.argsort(x); cw = np.cumsum(wt[o2]) / wt.sum()
    summ[f'IS_{k2}'] = [round(float(np.interp(p, cw, x[o2])), 4) for p in (0.16, 0.5, 0.84)]
summ['alias'] = ALIAS
print(json.dumps(summ, indent=1))
json.dump(summ, open(f'{OUT}/etv_summary_{TAG}.json', 'w'), indent=1)
