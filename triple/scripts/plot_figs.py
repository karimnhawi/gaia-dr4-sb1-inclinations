#!/usr/bin/env python
"""Figures: O-C diagram with the N-body / LTTE predictions, folded eclipses with the model, and the RV orbit.
Usage: python plot_figs.py DATADIR FIGDIR"""
import os, sys, json, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebmodel as eb
import etv_nbody as nb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

D, F = sys.argv[1], sys.argv[2]
os.makedirs(F, exist_ok=True)
TAG = 'imut0_alias+0_spoc67-cut92-cut94'
dr = np.load(f'{D}/etv/etv_draws_{TAG}.npz')
best = int(np.argmin(dr['chi_M3']))
pb = {k: float(dr[k][best]) for k in dr.files}
print('best draw', {k: round(v, 4) for k, v in pb.items()})
b = np.load(f'{D}/etv/etv_best_{TAG}.npz', allow_pickle=True)
t, n, e, sset = b['t'], b['n'].astype(float), b['e'], b['set']
w = 1 / e ** 2


def wls(y, extra=None):
    cols = [np.ones_like(y), n] + ([extra] if extra is not None else [])
    A = np.vstack(cols).T
    p = np.linalg.solve(A.T @ (A * w[:, None]), (A * w[:, None]).T @ y)
    return p, y - A @ p


# dense N-body run for the best draw (same set-up as etv_fit.py)
win = [(3120.0, 3890.0)]
P_in = pb['P_in_osc']
t_ref = win[0][0] - 1.0
lam = np.radians(pb['Om_in'] + 270.0) - 2 * np.pi * (t[0] - t_ref) / P_in
tg, tl, zz = nb.model_times(win, P_in, pb['mA'], pb['mB'] / 2, pb['mB'] / 2, pb['P'], pb['e'], pb['om'], pb['Tp'], pb['inc'],
                            i_in=pb['inc'], Om_in=pb['Om_in'], lam_in=lam)
ii = np.clip(np.searchsorted(tl, t), 1, len(tl) - 1)
ml = np.where(np.abs(t - tl[ii - 1]) < np.abs(t - tl[ii]), tl[ii - 1], tl[ii])
cm = np.polyfit(n, ml, 1)
p3, r3 = wls(t - (ml - np.polyval(cm, n)))
n_dense = np.round((tl - p3[0]) / p3[1])
dl_dense = tl - np.polyval(cm, n_dense)
# geometric only (dynamics)
ig = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
mg = np.where(np.abs(t - tg[ig - 1]) < np.abs(t - tg[ig]), tg[ig - 1], tg[ig])
cg = np.polyfit(n, mg, 1)
ng = np.round((tg - p3[0]) / p3[1])
dg_dense = tg - np.polyval(cg, ng)
# LTTE only (Keplerian) best draw
ratio = pb['ratio']
lt_obs = eb.ltte_pair(t, pb['P'], pb['e'], pb['K'], pb['om'], pb['Tp'], ratio)
p1, r1 = wls(t - lt_obs)
lt_dense = eb.ltte_pair(tl, pb['P'], pb['e'], pb['K'], pb['om'], pb['Tp'], ratio)
p0, r0 = wls(t)
chi = dict(M0=float(np.sum(r0 ** 2 * w)), M1=float(np.sum(r1 ** 2 * w)), M3=float(np.sum(r3 ** 2 * w)))
print('chi2 best draw', chi)

# O-C relative to the M3 linear ephemeris
oc = (t - (p3[0] + p3[1] * n)) * 1440
m3c = dl_dense * 1440
m1c = (lt_dense + (p1[0] + p1[1] * n_dense) - (p3[0] + p3[1] * n_dense)) * 1440
m0c = ((p0[0] + p0[1] * n_dense) - (p3[0] + p3[1] * n_dense)) * 1440
dyn = dg_dense * 1440
# binned O-C (about 2-d groups)
grp = []
for s in np.unique(sset):
    ts = t[sset == s]
    edges = np.arange(ts.min() - 1e-6, ts.max() + 2.0, 2.0)
    for a_, b_ in zip(edges[:-1], edges[1:]):
        m = (sset == s) & (t >= a_) & (t < b_)
        if m.sum() >= 2:
            ww = w[m]
            grp.append((np.sum(t[m] * ww) / ww.sum(), np.sum(oc[m] * ww) / ww.sum(), 1440 / np.sqrt(ww.sum()), m.sum()))
grp = np.array(grp)
np.savetxt(f'{F}/oc_binned.csv', grp, delimiter=',', header='t_btjd,oc_min,err_min,n_eclipses', fmt='%.5f')

fig = plt.figure(figsize=(11, 7.5))
gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.4, 0.6])
ax0 = fig.add_subplot(gs[0, :])
ax0.plot(tl, m3c, '-', color='tab:red', lw=1.2, label='N-body: light time + dynamics (coplanar), predicted')
ax0.plot(tl, m1c, '--', color='tab:blue', lw=1, label='light time only (Keplerian), predicted')
ax0.plot(tl, dyn - np.mean(dyn), ':', color='tab:green', lw=1, label='dynamical part only')
ax0.plot(tl, m0c, '-', color='0.5', lw=0.8, label='linear ephemeris (best fit)')
ax0.errorbar(grp[:, 0], grp[:, 1], grp[:, 2], fmt='ko', ms=3.5, capsize=0, label='TESS (2-d means)')
Tp0 = pb['Tp']
for k in range(14, 21):
    tp = Tp0 + k * pb['P']
    if 3120 < tp < 3890:
        ax0.axvline(tp, color='0.85', lw=0.8, zorder=0)
ax0.set_xlim(3110, 3895)
ax0.set_ylabel('O − C (min)')
PUB = bool(os.environ.get('PUB'))  # journal version: no title/footer, the caption carries them
if not PUB:
    ax0.set_title('TIC 209218292 inner-pair eclipse times (grey lines: outer periastron)', fontsize=10)
ax0.legend(fontsize=7, ncol=2, loc='lower left')
labs = {'spoc67': 'Sector 67 (2023, outer periastron)', 'cut92': 'Sector 92 (2025)', 'cut94': 'Sector 94 (2025)'}
for j, s in enumerate(['spoc67', 'cut92', 'cut94']):
    ax = fig.add_subplot(gs[1, j])
    m = sset == s
    ax.errorbar(t[m], oc[m], e[m] * 1440, fmt='.', color='0.6', ms=3, elinewidth=0.6, zorder=1)
    g = (grp[:, 0] >= t[m].min() - 1) & (grp[:, 0] <= t[m].max() + 1)
    ax.errorbar(grp[g, 0], grp[g, 1], grp[g, 2], fmt='ko', ms=4, zorder=3)
    md = (tl > t[m].min() - 1) & (tl < t[m].max() + 1)
    ax.plot(tl[md], m3c[md], '-', color='tab:red', lw=1.5, zorder=4)
    ax.plot(tl[md], m1c[md], '--', color='tab:blue', lw=1.2, zorder=4)
    ax.plot(tl[md], m0c[md], '-', color='0.5', lw=1, zorder=4)
    ax.set_ylim(-16, 16)
    ax.set_title(labs[s], fontsize=9)
    ax.set_xlabel('BTJD')
    if j == 0:
        ax.set_ylabel('O − C (min)')
    axr = fig.add_subplot(gs[2, j])
    axr.axhline(0, color='0.5', lw=0.8)
    axr.errorbar(grp[g, 0], grp[g, 1] - np.interp(grp[g, 0], tl, m3c), grp[g, 2], fmt='ko', ms=3)
    axr.set_ylim(-5, 5)
    if j == 0:
        axr.set_ylabel('resid. (min)')
if not PUB:
    fig.text(0.5, 0.005, f"chi2 (133 eclipses): linear {chi['M0']:.0f}, light-time only {chi['M1']:.0f}, N-body {chi['M3']:.0f}  (best RV-posterior draw)", ha='center', fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(f'{F}/oc_diagram.png', dpi=130)
if PUB:
    fig.savefig(f'{F}/oc_diagram.pdf')
plt.close(fig)

# ---- folded eclipses with the model
z = np.load(f'{D}/eb/ebfit_cut67-cut92-cut94.npz')
X, Y, S, mod, P = z['X'], z['Y'], z['S'], z['model'], float(z['P_in'])
chn = z['chain']
dsc = np.array([1.0, np.median(chn[:, 7]), np.median(chn[:, 8])])
dmean = float(np.sum([np.sum(S == i) * dsc[i] for i in range(3)]) / len(S))   # point-weighted mean depth scale
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (c0, lab) in zip(axs, [(0.0, 'eclipse A (phase 0)'), (P / 2, 'eclipse B (phase 0.5)')]):
    m = np.abs(X - c0) < 0.11
    x = (X[m] - c0) * 24
    ax.plot(x, (Y[m] - 1) * 1e3, ',', color='0.7')
    bins = np.linspace(-2.64, 2.64, 45)
    idx = np.digitize(x, bins)
    xb = [np.mean(x[idx == i]) for i in range(1, len(bins)) if np.sum(idx == i) > 5]
    yb = [np.mean(Y[m][idx == i]) for i in range(1, len(bins)) if np.sum(idx == i) > 5]
    eb_ = [np.std(Y[m][idx == i]) / np.sqrt(np.sum(idx == i)) for i in range(1, len(bins)) if np.sum(idx == i) > 5]
    ax.errorbar(xb, (np.array(yb) - 1) * 1e3, np.array(eb_) * 1e3, fmt='ko', ms=3)
    o = np.argsort(x)
    # model for the first sector's scale only (d = 1)
    mm = m & (S == 0)
    oo = np.argsort(X[mm])
    ax.plot((X[mm][oo] - c0) * 24, (mod[mm][oo] - 1) * 1e3 * dmean, '-', color='tab:red', lw=1.5, label=f'best model (mean depth scale {dmean:.3f})')
    ax.set_xlabel('hours from mid-eclipse')
    ax.set_title(lab, fontsize=9)
    ax.set_ylim(-4.5, 2)
axs[0].set_ylabel('relative flux - 1 (ppt)')
axs[0].legend(fontsize=7, loc='lower left')
fig.suptitle('TESS sectors 67, 92, 94 (own FFI photometry), aligned on the N-body eclipse times', fontsize=9)
fig.tight_layout()
fig.savefig(f'{F}/folded_eclipses.png', dpi=130)
plt.close(fig)

# ---- RV orbit
ep = pd.read_parquet(f'{D}/gaia/gaia_rv_epochs_local.parquet')
post = np.load(f'{D}/rv/rv_post.npz')
pm = {k: float(np.median(post[k])) for k in ('P', 'e', 'K', 'om', 'Tp', 'gamma')}
tb = ep.t.values - 1802.5
ph = ((tb - pm['Tp']) / pm['P']) % 1
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.errorbar(ph, ep.rv, ep.rv_err, fmt='ko', ms=3)
pp = np.linspace(0, 1, 500)
ax.plot(pp, eb.rv(pm['Tp'] + pp * pm['P'], pm['P'], pm['e'], pm['K'], pm['om'], pm['Tp'], pm['gamma']), 'r-')
rv_rave = (2454641.11 - 2457000 - pm['Tp']) / pm['P'] % 1
ax.errorbar([rv_rave], [-19.98], [1.72], fmt='bs', ms=4, label='RAVE 2008 (not fitted)')
for nm, tt in [('S67', 3138.7), ('S92', 3815.9), ('S94', 3869.0)]:
    x = ((tt - pm['Tp']) / pm['P']) % 1
    ax.axvline(x, color='0.8', lw=4, zorder=0)
    ax.text(x + 0.01, 12, nm, fontsize=7)
ax.set_xlabel('outer orbital phase (0 = periastron)')
ax.set_ylabel('RV of the F star (km/s)')
ax.legend(fontsize=7)
ax.set_title(f"Gaia DR4 RVS: P={pm['P']:.2f} d, e={pm['e']:.2f}, K={pm['K']:.1f} km/s", fontsize=9)
fig.tight_layout()
fig.savefig(f'{F}/rv_orbit.png', dpi=130)
json.dump(dict(best_draw=pb, chi2=chi), open(f'{F}/plot_figs.json', 'w'), indent=1)
print('done')
