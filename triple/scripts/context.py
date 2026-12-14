#!/usr/bin/env python
"""Context: where does (P_out = 192.4 d, e_out = 0.70, P_out/P_in = 212) sit among known compact triples?

Inputs (VizieR): Borkovits et al. 2016 Kepler ETV triples (J/MNRAS/455/4136 tables 3+4) and the Tokovinin MSC
(J/ApJS/235/6 systems + orbits, Dec 2023 version). Also the Mardling & Aarseth (2001) stability margin.
Usage: python context.py DATADIR OUTDIR
"""
import os, sys, json
import numpy as np, pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def rd(f):
    import io
    L = [l for l in open(f).read().split('\n')]
    h = next(i for i, l in enumerate(L) if l.startswith('recno'))
    body = [L[h]] + [l for l in L[h + 3:] if l.strip()]
    df = pd.read_csv(io.StringIO('\n'.join(body)), sep='\t', dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda c: c.str.strip() if pd.api.types.is_string_dtype(c) else c)


UNIT = {'d': 1.0, 'y': 365.25, 'k': 365.25e3, 'M': 365.25e6, 'h': 1 / 24., 'm': 1 / 1440.}
res = {}
# ---- Borkovits 2016
b = pd.concat([rd(f'{D}/borkovits16_table3.tsv'), rd(f'{D}/borkovits16_table4.tsv'), rd(f'{D}/borkovits16_table6.tsv')])
b = b.drop_duplicates('KIC', keep='last')
b = b[b.KIC.notna() & (b.KIC != '')]
P1, P2, e2 = (pd.to_numeric(b[c], errors='coerce').values for c in ('P1', 'P2', 'e2'))
ar = pd.to_numeric(b['Aratio'], errors='coerce').values
m = np.isfinite(P1) & np.isfinite(P2) & np.isfinite(e2)
P1, P2, e2, ar = P1[m], P2[m], e2[m], ar[m]
s = P2 < 365.25
res['borkovits16'] = dict(n=int(m.sum()), n_Pout_lt_1yr=int(s.sum()), median_e_out_Pout_lt_1yr=float(np.median(e2[s])),
                          frac_e_ge_0p68_Pout_lt_1yr=float(np.mean(e2[s] >= 0.68)), n_e_ge_0p68_Pout_lt_1yr=int(np.sum(e2[s] >= 0.68)),
                          ratio_range_Pout_lt_1yr=[float(np.min(P2[s] / P1[s])), float(np.max(P2[s] / P1[s]))],
                          n_ratio_lt_212_Pout_lt_1yr=int(np.sum((P2 / P1)[s] < 212)),
                          examples_e_ge_0p6=[dict(KIC=k, P1=float(p1), P2=float(p2), e2=float(ee), ratio=round(float(p2 / p1), 1), Adyn_over_Altte=float(a_) if np.isfinite(a_) else None)
                                             for k, p1, p2, ee, a_ in zip(b.KIC.values[m], P1, P2, e2, ar) if ee >= 0.6 and p2 < 400])
bork = pd.DataFrame(dict(P1=P1, P2=P2, e2=e2, src='Borkovits+16 (Kepler ETV)'))

# ---- MSC: inner subsystem + its parent (outer) orbit
sy = rd(f'{D}/msc_systems.tsv')
orb = rd(f'{D}/msc_orbits.tsv')
sy['Pd'] = pd.to_numeric(sy.Per, errors='coerce') * sy.x_Per.map(UNIT)
orb['Pd'] = pd.to_numeric(orb.Per, errors='coerce') * orb.x_Per.map(UNIT)
orb['e'] = pd.to_numeric(orb.e, errors='coerce')
ecc = {(r.ID, r.Syst.replace(' ', '')): r.e for r in orb.itertuples()}
rows = []
for idv, g in sy.groupby('ID'):
    for r in g.itertuples():
        if r.Parent in ('*', '', None) or not np.isfinite(r.Pd):
            continue
        par = g[(g.Prim == r.Parent) | (g.Sec == r.Parent)]
        if len(par) != 1:
            continue
        p = par.iloc[0]
        if not np.isfinite(p.Pd) or p.Pd <= r.Pd:
            continue
        e_out = ecc.get((idv, f'{p.Prim},{p.Sec}'), np.nan)
        rows.append(dict(ID=idv, inner=f'{r.Prim},{r.Sec}', outer=f'{p.Prim},{p.Sec}', P1=r.Pd, P2=p.Pd, e2=e_out, m_out=p.Mass2, m_in1=r.Mass1, m_in2=r.Mass2))
msc = pd.DataFrame(rows)
msc.to_csv(f'{OUT}/msc_triples.csv', index=False)
s = (msc.P2 < 365.25) & msc.e2.notna()
mm = msc[s]
res['msc'] = dict(n_pairs=int(len(msc)), n_Pout_lt_1yr_with_e=int(s.sum()), median_e_out=float(mm.e2.median()),
                  frac_e_ge_0p68=float(np.mean(mm.e2 >= 0.68)), n_e_ge_0p68=int(np.sum(mm.e2 >= 0.68)),
                  ratio_median=float(np.median(mm.P2 / mm.P1)),
                  high_e=[dict(ID=r.ID, inner=r.inner, P1=round(r.P1, 3), P2=round(r.P2, 2), e2=r.e2, ratio=round(r.P2 / r.P1, 1)) for r in mm[mm.e2 >= 0.6].itertuples()])

# ---- stability (Mardling & Aarseth 2001), this system
def ma01(P1, P2, e2, mA, mB, imut_deg=0.0):
    a_ratio = (P2 / P1) ** (2 / 3) * ((mA + mB) / mB) ** (1 / 3)
    Y = a_ratio * (1 - e2)
    qout = mA / mB
    Ycrit = 2.8 * (1 + qout) ** 0.4 * (1 + e2) ** 0.4 * (1 - e2) ** (-0.2) * (1 - 0.3 * imut_deg / 180)
    return Y, Ycrit


eg = np.linspace(0.3, 0.97, 2000)
Yg, Ycg = ma01(0.906644, 192.4, eg, 1.30, 1.15)
E_MAX = float(eg[np.argmax(Yg / Ycg < 1)])
rng = np.random.default_rng(1)
e_s = rng.normal(0.701, 0.025, 20000)
mA_s = rng.normal(1.30, 0.10, 20000)
mB_s = rng.normal(1.15, 0.06, 20000)
Y, Yc = ma01(0.906644, 192.40, e_s, mA_s, mB_s)
res['stability_MA01'] = dict(e_out_max_stable=E_MAX, a_out_over_a_in=float(np.median((192.4 / 0.906644) ** (2 / 3) * ((mA_s + mB_s) / mB_s) ** (1 / 3))),
                             Rp_out_over_a_in=[float(np.percentile(Y, p)) for p in (16, 50, 84)],
                             Y_crit=[float(np.percentile(Yc, p)) for p in (16, 50, 84)],
                             margin_Y_over_Ycrit=[float(np.percentile(Y / Yc, p)) for p in (16, 50, 84)],
                             P_in_max_stable_d=float(0.906644 * (Y.mean() / Yc.mean()) ** 1.5))
# KOI-126, HD 181068, KIC 7289157 etc. for comparison (literature values)
lit = [dict(name='KOI-126', P1=1.7671, P2=33.92, e2=0.305, ref='Carter+2011, Yenawine+2022'),
       dict(name='HD 181068', P1=0.9057, P2=45.47, e2=0.0, ref='Derekas+2011, Borkovits+2013'),
       dict(name='KIC 7289157', P1=5.2665, P2=243.0, e2=0.31, ref='Rappaport+2013'),
       dict(name='HD 144548', P1=1.6278, P2=33.95, e2=0.27, ref='Alonso+2015'),
       dict(name='lambda Tau', P1=3.953, P2=33.03, e2=0.15, ref='Ebbighausen & Struve 1956 / Tokovinin MSC'),
       dict(name='KIC 6543674', P1=2.391, P2=1101.4, e2=0.60, ref='Masuda+2015'),
       dict(name='TIC 290061484', P1=1.795, P2=24.46, e2=0.0, ref='Kostov+2024'),
       dict(name='this system (TIC 209218292)', P1=0.906644, P2=192.40, e2=0.701, ref='this work')]
for L in lit:
    L['ratio'] = round(L['P2'] / L['P1'], 1)
res['literature_examples'] = lit
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(f'{OUT}/context.json', 'w'), indent=1, default=float)

# figure: e_out vs P_out/P_in for P_out < 1 yr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.2, 4.4))
sm = mm
ax.scatter(sm.P2 / sm.P1, sm.e2, s=10, c='0.6', label=f'MSC (Tokovinin), P_out < 1 yr (N={len(sm)})')
s2 = bork.P2 < 365.25
ax.scatter(bork.P2[s2] / bork.P1[s2], bork.e2[s2], s=14, marker='s', facecolors='none', edgecolors='tab:blue', label=f'Kepler ETV triples, P_out < 1 yr (N={int(s2.sum())})')
for L in lit[:-1]:
    if L['P2'] < 365.25:
        ax.scatter(L['ratio'], L['e2'], marker='D', color='tab:green', s=22)
        ax.annotate(L['name'], (L['ratio'], L['e2']), fontsize=7, xytext=(3, 3), textcoords='offset points')
ax.scatter(212.2, 0.701, marker='*', s=180, color='tab:red', zorder=5, label='TIC 209218292')
xx = np.logspace(0.7, 4, 300)
# MA01 limit for q_out = 1.1 in the (P2/P1, e) plane
ee = np.linspace(0, 0.97, 400)
lim = []
for e_ in ee:
    Yc_ = 2.8 * (2.1) ** 0.4 * (1 + e_) ** 0.4 * (1 - e_) ** (-0.2)
    a_r = Yc_ / (1 - e_)
    lim.append((a_r / (2.46 / 1.15) ** (1 / 3)) ** 1.5)
ax.plot(lim, ee, 'k--', lw=1, label='Mardling-Aarseth limit (q_out = 1.1)')
ax.set_xscale('log')
ax.set_xlabel('P_out / P_in')
ax.set_ylabel('e_out')
ax.set_xlim(4, 3e4)
ax.set_ylim(-0.02, 1.0)
ax.legend(fontsize=7, loc='upper right')
fig.tight_layout()
fig.savefig(f'{OUT}/context_e_ratio.png', dpi=130)
