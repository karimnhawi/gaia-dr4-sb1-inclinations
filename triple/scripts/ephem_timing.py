#!/usr/bin/env python
"""Ephemeris and eclipse times for the inner pair of TIC 209218292.

1. Fit a template (two limb-darkened spheres, k = 1, L_pair = 0.023) to the SPOC 2-min sector-67 data.
2. Per light curve: local ephemeris T_s (mid-sector) with the S67 period, then the global half-cycle count.
3. Individual eclipse times (both eclipse types on the half-period grid): time shift + depth scale + local
   linear baseline per eclipse; errors from the chi2 curvature scaled to the local residual rms.
Outputs: timing/eclipse_times.csv, timing/sector_times.json, timing/template.json

Usage: python ephem_timing.py LCS.npz OUTDIR
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebmodel as eb

LCS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
z = np.load(LCS)
SETS = ['spoc67', 'cut67', 'qlp67', 'cut92', 'qlp92', 'cut94', 'qlp94']
D = {k: (z[k + '_t'].astype(float), z[k + '_f'].astype(float), z[k + '_e'].astype(float), float(z[k + '_exp'])) for k in SETS}
LPAIR = 0.023
U = (0.30, 0.30, 0.30, 0.30)
P0, T00 = 2 * 0.4534568924025461, 3127.0072595490383
WIN = 0.11   # half window around each eclipse used in fits (d)


def near(t, T0, P, w=WIN):
    ph = ((t - T0) / (P / 2)) % 1
    ph[ph > 0.5] -= 1
    return np.abs(ph * P / 2) < w


def model(t, T0, P, inc, rsum, J, exp_s, nsub):
    L1 = LPAIR / (1 + J)
    return eb.flux(t, T0, P, inc, rsum / 2, rsum / 2, L1, LPAIR - L1, U, exp_s, nsub)


# ---------- 1. template on SPOC 2-min S67
t, f, e, ex = D['spoc67']
m = near(t, T00, P0, 0.2)
t1, f1 = t[m], f[m]
sig = np.std(f[~near(t, T00, P0, 0.08)])


def res1(p):
    T0, P, inc, rsum, J, c0 = p
    return (model(t1, T0, P, inc, rsum, J, 0, 1) * c0 - f1) / sig


best = None
for inc0 in (70., 75., 80.):
    for rs0 in (0.25, 0.30, 0.38):
        r = least_squares(res1, [T00, P0, inc0, rs0, 1.0, 1.0], x_scale=[1e-3, 1e-5, 1, 0.01, 0.1, 1e-3],
                          bounds=([T00 - 0.05, P0 - 1e-3, 50, 0.05, 0.2, 0.99], [T00 + 0.05, P0 + 1e-3, 90, 0.9, 5, 1.01]))
        if best is None or r.cost < best.cost:
            best = r
T0s, Ps, incs, rsums, Js, c0s = best.x
J_ = best.jac
cov = np.linalg.inv(J_.T @ J_) * (2 * best.cost / (len(t1) - len(best.x)))
perr = np.sqrt(np.diag(cov))
T0s, Ps, incs, rsums, Js, c0s = [float(x) for x in best.x]
tmpl = dict(T0=T0s, P=Ps, inc=incs, rsum=rsums, J=Js, c0=c0s, err=perr.tolist(), chi2r=2 * best.cost / (len(t1) - 6), sig_ppt=sig * 1e3,
            note='template fit only: L_pair fixed 0.023, k=1, u=0.3/0.3; inc/rsum degenerate')
print('template', json.dumps(tmpl), flush=True)
json.dump(tmpl, open(f'{OUT}/template.json', 'w'), indent=1)


def tmodel(t, Tc, exp_s, nsub):
    """eclipse-shape template centred at Tc (mean of the two eclipse types: J forced to 1)"""
    return model(t, Tc, Ps, incs, rsums, 1.0, exp_s, nsub)


# ---------- 2. sector reference times (shape fixed, period fixed to S67 local period)
sect = {}
for k, (t, f, e, ex) in D.items():
    nsub = 3 if ex >= 150 else 1
    mid = 0.5 * (t.min() + t.max())
    n_mid = np.round((mid - T0s) / (Ps / 2))
    Tg = T0s + n_mid * Ps / 2
    # coarse scan over one half period for the phase, then refine
    grid = Tg + np.linspace(-Ps / 4, Ps / 4, 401)
    sg = np.std(f)
    chi = []
    for Tc in grid:
        mm = near(t, Tc, Ps)
        chi.append(np.sum(((tmodel(t[mm], Tc, ex, nsub) - f[mm]) / sg) ** 2) - np.sum(((1 - f[mm]) / sg) ** 2))
    Tc0 = grid[int(np.argmin(chi))]
    mm = near(t, Tc0, Ps, 0.15)
    tt, ff = t[mm], f[mm]
    sg = np.std(ff[~near(tt, Tc0, Ps, 0.07)])

    def rs(p):
        return ((1 + p[2]) * (1 - p[1] * (1 - tmodel(tt, p[0], ex, nsub))) - ff) / sg
    r = least_squares(rs, [Tc0, 1.0, 0.0], x_scale=[1e-3, 0.1, 1e-4])
    cv = np.linalg.inv(r.jac.T @ r.jac) * (2 * r.cost / (len(tt) - 3))
    sect[k] = dict(T=r.x[0], T_err=float(np.sqrt(cv[0, 0])), depth_scale=float(r.x[1]), depth_scale_err=float(np.sqrt(cv[1, 1])),
                   n_half=int(n_mid), t_mid=float(mid), chi2r=float(2 * r.cost / (len(tt) - 3)), dchi2_vs_flat=float(-min(chi)))
    print(k, json.dumps(sect[k]), flush=True)

# half-cycle numbers relative to the S67 SPOC reference and a linear ephemeris through spoc67/cut92/cut94
ref = sect['spoc67']['T']
for k in sect:
    sect[k]['E_half'] = float((sect[k]['T'] - ref) / (Ps / 2))
print('half-cycle counts', {k: round(v['E_half'], 3) for k, v in sect.items()}, flush=True)
main = ['spoc67', 'cut92', 'cut94']
E = np.array([np.round(sect[k]['E_half']) for k in main])
T = np.array([sect[k]['T'] for k in main])
W = np.array([1 / sect[k]['T_err'] ** 2 for k in main])
A = np.vstack([np.ones(3), E]).T
c = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * T))
Phalf = c[1]
oc = T - A @ c
print('linear ephemeris through 3 sectors: T0 %.6f P_in %.7f d; O-C (min):' % (c[0], 2 * Phalf), np.round(oc * 1440, 2),
      'errors (min):', np.round(1440 / np.sqrt(W), 2), flush=True)
json.dump(dict(sectors=sect, lin_T0=c[0], lin_P_in=2 * Phalf, lin_oc_min=(oc * 1440).tolist()), open(f'{OUT}/sector_times.json', 'w'), indent=1)

# ---------- 3. individual eclipse times
rows = []
for k, (t, f, e, ex) in D.items():
    nsub = 3 if ex >= 150 else 1
    n0 = int(np.floor((t.min() - c[0]) / Phalf)) - 1
    n1 = int(np.ceil((t.max() - c[0]) / Phalf)) + 1
    for n in range(n0, n1 + 1):
        Tp = c[0] + n * Phalf
        mm = np.abs(t - Tp) < WIN
        tt, ff = t[mm], f[mm]
        # coverage: need data on both sides of the eclipse and in the core
        if (np.sum(np.abs(tt - Tp) < 0.025) < (3 if ex > 150 else 6)) or np.sum(tt < Tp - 0.04) < 5 or np.sum(tt > Tp + 0.04) < 5:
            continue
        sg = np.std(ff[np.abs(tt - Tp) > 0.045]) if np.sum(np.abs(tt - Tp) > 0.045) > 10 else np.std(ff)

        def rs(p):
            base = p[2] + p[3] * (tt - Tp)
            return (base * (1 - p[1] * (1 - tmodel(tt, p[0], ex, nsub))) - ff) / sg
        r = least_squares(rs, [Tp, 1.0, 1.0, 0.0], x_scale=[1e-3, 0.1, 1e-4, 1e-3],
                          bounds=([Tp - 0.03, 0.0, 0.98, -0.1], [Tp + 0.03, 3.0, 1.02, 0.1]))
        chi2r = 2 * r.cost / max(len(tt) - 4, 1)
        try:
            cv = np.linalg.inv(r.jac.T @ r.jac) * max(chi2r, 1.0)
            terr = float(np.sqrt(cv[0, 0]))
        except np.linalg.LinAlgError:
            continue
        rows.append(dict(set=k, n_half=n, kind=('A' if n % 2 == 0 else 'B'), T_pred=Tp, T=r.x[0], T_err=terr, depth_scale=r.x[1],
                         n_pts=int(len(tt)), chi2r=chi2r, at_bound=bool(abs(r.x[0] - Tp) > 0.0295)))
import csv
with open(f'{OUT}/eclipse_times.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for k in SETS:
    rr = [x for x in rows if x['set'] == k and not x['at_bound']]
    oc = np.array([x['T'] - x['T_pred'] for x in rr]) * 1440
    er = np.array([x['T_err'] for x in rr]) * 1440
    print(f'{k}: {len(rr)} eclipses, median err {np.median(er):.2f} min, O-C rms {np.std(oc):.2f} min, weighted mean {np.sum(oc / er**2) / np.sum(1 / er**2):.2f} +- {1 / np.sqrt(np.sum(1 / er**2)):.2f} min, chi2r {np.mean((oc - np.mean(oc))**2 / er**2):.2f}')
print('done')
