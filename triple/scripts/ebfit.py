#!/usr/bin/env python
"""MCMC fit of the diluted eclipses of the inner pair (two limb-darkened spheres, circular orbit).

Each eclipse window (|t - T_ecl| < 0.11 d) is aligned on the eclipse time predicted by the best N-body ETV model
(linear ephemeris + light time + dynamics), and normalised by a straight line fitted to its out-of-eclipse parts.
Free: inc, rsum = (R1+R2)/a, k = R2/R1, J (surface-brightness ratio 2/1), L_pair (third-light complement,
prior N(0.023, 0.005) from the SED), LD u1, u2 (same for both stars, priors N(0.22, 0.1), N(0.38, 0.1)),
depth scale of the later sectors relative to the first (d2, d3; tests for depth changes / crowding).
Physical check: a from Kepler's law with M_pair from the ETV posterior -> R1, R2 versus M-dwarf radii.

Usage: python ebfit.py LCS.npz ETV_BEST.npz OUTDIR set1,set2,set3 [nsteps]
"""
import os, sys, json
import numpy as np, emcee
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebmodel as eb

LCS, BEST, OUT, SETS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
NSTEP = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
os.makedirs(OUT, exist_ok=True)
z = np.load(LCS)
b = np.load(BEST, allow_pickle=True)
tb, nb_, eb_, dl = b['t'], b['n'].astype(float), b['e'], b['dl']
w = 1 / eb_ ** 2
A = np.vstack([np.ones_like(nb_), nb_]).T
p = np.linalg.solve(A.T @ (A * w[:, None]), (A * w[:, None]).T @ (tb - dl))
o = np.argsort(tb)
P_in = 2 * p[1]


def t_model(n):
    tl = p[0] + p[1] * n
    return tl + np.interp(tl, tb[o], dl[o])


WIN, CORE = 0.11, 0.045
data = []
for si, s in enumerate(SETS):
    t, f = z[s + '_t'].astype(float), z[s + '_f'].astype(float)
    ex = float(z[s + '_exp'])
    n0 = int(np.floor((t.min() - p[0]) / p[1])) - 1
    n1 = int(np.ceil((t.max() - p[0]) / p[1])) + 1
    for n in range(n0, n1 + 1):
        tc = t_model(n)
        m = np.abs(t - tc) < WIN
        if m.sum() < 20:
            continue
        tt, ff = t[m], f[m]
        oot = np.abs(tt - tc) > CORE
        if np.sum(oot & (tt < tc)) < 5 or np.sum(oot & (tt > tc)) < 5 or np.sum(~oot) < 5:
            continue
        c = np.polyfit(tt[oot] - tc, ff[oot], 1)
        ff = ff / np.polyval(c, tt - tc)
        # phase relative to this eclipse, mapped to an equivalent time on a strict P_in grid
        kind = n % 2
        data.append((si, kind, tt - tc + kind * P_in / 2, ff, ex))
S = np.concatenate([np.full(len(d[2]), d[0]) for d in data])
X = np.concatenate([d[2] for d in data])
Y = np.concatenate([d[3] for d in data])
EXP = np.concatenate([np.full(len(d[2]), d[4]) for d in data])
sig = np.empty_like(Y)
for si in range(len(SETS)):
    m = (S == si) & (np.abs(((X + P_in / 4) % (P_in / 2)) - P_in / 4) > CORE)
    sig[S == si] = 1.4826 * np.median(np.abs(Y[m] - np.median(Y[m])))
print('points', len(Y), {s: int(np.sum(S == i)) for i, s in enumerate(SETS)}, 'sigma ppt', [round(float(sig[S == i][0]) * 1e3, 3) for i in range(len(SETS))], flush=True)
NSUB = np.where(EXP > 150, 3, 1)
m3, m1 = NSUB == 3, NSUB == 1


GSTEP = 20.0 / 86400
G = np.arange(-WIN - 0.004, WIN + 0.004, GSTEP)
NBOX = int(round(200.0 / 20.0))
eb.NANN = 150
KIND = np.where(np.abs(X) < P_in / 4, 0, 1)
XLOC = np.where(KIND == 0, X, X - P_in / 2)


def smooth(f):
    k = np.ones(NBOX) / NBOX
    return np.convolve(np.pad(f, (NBOX // 2, NBOX - 1 - NBOX // 2), mode='edge'), k, mode='valid')


def lc(theta):
    inc, rsum, lnk, J, Lp, u1, u2, d2, d3 = theta
    k = np.exp(lnk)
    r1 = rsum / (1 + k)
    r2 = rsum - r1
    # light ratio with LD: L2/L1 = k^2 J (J = ratio of disk-averaged surface brightness)
    L1 = Lp / (1 + k ** 2 * J)
    L2 = Lp - L1
    u = (u1, u2, u1, u2)
    f0 = eb.flux(G, 0.0, P_in, inc, r1, r2, L1, L2, u)
    f1 = eb.flux(G + P_in / 2, 0.0, P_in, inc, r1, r2, L1, L2, u)
    out = np.empty_like(Y)
    for kind, fg in ((0, f0), (1, f1)):
        fs = smooth(fg)
        mk = KIND == kind
        out[mk & m3] = np.interp(XLOC[mk & m3], G, fs)
        out[mk & m1] = np.interp(XLOC[mk & m1], G, fg)
    sc = np.ones_like(Y)
    if len(SETS) > 1:
        sc[S == 1] = d2
    if len(SETS) > 2:
        sc[S == 2] = d3
    return 1 - sc * (1 - out)


def lnprob(theta):
    inc, rsum, lnk, J, Lp, u1, u2, d2, d3 = theta
    if not (60 < inc < 90 and 0.05 < rsum < 0.8 and -0.6 < lnk < 0.6 and 0.2 < J < 5 and 0.002 < Lp < 0.1
            and 0 < u1 < 1 and -0.5 < u2 < 1 and u1 + u2 < 1 and 0.6 < d2 < 1.4 and 0.6 < d3 < 1.4):
        return -np.inf
    # geometric requirement: eclipses must happen
    if np.cos(np.radians(inc)) > rsum:
        return -np.inf
    lp = -0.5 * ((Lp - 0.023) / 0.005) ** 2 - 0.5 * ((u1 - 0.22) / 0.1) ** 2 - 0.5 * ((u2 - 0.38) / 0.1) ** 2
    r = (lc(theta) - Y) / sig
    return lp - 0.5 * np.sum(r ** 2)


x0 = np.array([79.8, 0.276, 0.0, 1.1, 0.023, 0.22, 0.38, 1.0, 1.0])
nw, nd = 36, len(x0)
rng = np.random.default_rng(3)
p0 = x0 + rng.normal(0, 1, (nw, nd)) * np.array([0.3, 0.01, 0.05, 0.05, 0.002, 0.03, 0.03, 0.02, 0.02])
sam = emcee.EnsembleSampler(nw, nd, lnprob)
sam.run_mcmc(p0, NSTEP, progress=False)
ch = sam.get_chain(discard=NSTEP // 2, thin=10, flat=True)
lpv = sam.get_log_prob(discard=NSTEP // 2, thin=10, flat=True)
names = ['inc', 'rsum', 'lnk', 'J', 'Lpair', 'u1', 'u2', 'd2', 'd3']
q = lambda x: [round(float(np.percentile(x, pp)), 5) for pp in (2.5, 16, 50, 84, 97.5)]
res = {nm: q(ch[:, i]) for i, nm in enumerate(names)}
res['k'] = q(np.exp(ch[:, 2]))
best = ch[np.argmax(lpv)]
res['best'] = dict(zip(names, [float(x) for x in best]))
res['chi2_best'] = float(np.sum(((lc(best) - Y) / sig) ** 2))
res['n_points'] = int(len(Y))
res['acc'] = float(np.mean(sam.acceptance_fraction))
try:
    res['tau'] = [float(x) for x in sam.get_autocorr_time(discard=NSTEP // 2, quiet=True)]
except Exception:
    pass
# physical scale: M_pair from the ETV best draw (and its range), P_in
GM = 2.959122082855911e-4   # AU^3/day^2 per Msun
for Mp in (1.05, 1.14, 1.25):
    a_au = (GM * Mp * P_in ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    a_rs = a_au * 215.032
    r1 = ch[:, 1] / (1 + np.exp(ch[:, 2]))
    res[f'a_Rsun_M{Mp}'] = round(float(a_rs), 3)
    res[f'R1_M{Mp}'] = q(r1 * a_rs)
    res[f'R2_M{Mp}'] = q((ch[:, 1] - r1) * a_rs)
    res[f'Rsum_M{Mp}'] = q(ch[:, 1] * a_rs)
# impact parameter in units of (R1+R2)
res['b_over_rsum'] = q(np.cos(np.radians(ch[:, 0])) / ch[:, 1])
res['P_in'] = P_in
res['sets'] = SETS
print(json.dumps(res, indent=1))
tag = '-'.join(SETS)
json.dump(res, open(f'{OUT}/ebfit_{tag}.json', 'w'), indent=1)
np.savez(f'{OUT}/ebfit_{tag}.npz', chain=ch, lp=lpv, X=X, Y=Y, S=S, sig=sig, model=lc(best), P_in=P_in)
