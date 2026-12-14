"""Figure for the research note: (a) validation of fixed-period inclinations against DR4 AstroSpectroSB1,
(b) photocentre/velocity ratio vs companion mass for Sun-like primaries, candidates marked."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, out = sys.argv[1], sys.argv[2]
a = pd.read_parquet(f'{D}/anchored_all.parquet')
x = a[(a.solution_type == 'AstroSpectroSB1') & a.detected & (a.frac_multipeak < 0.05)].drop_duplicates('source_id')
o = pq.read_table(f'{D}/derived_nss_orbits.parquet', columns=['source_id', 'solution_type', 'inclination']).to_pandas()
o = o[o.solution_type == 'AstroSpectroSB1'].drop_duplicates('source_id')
g = x.merge(o[['source_id', 'inclination']], on='source_id'); g = g[np.isfinite(g.inclination)]
ns = pd.read_csv(f'{D}/vet/ns_candidates.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
ax[0].hexbin(g.inclination, g.inc, gridsize=90, bins='log', cmap='Greys', mincnt=1)
ax[0].plot([0, 180], [0, 180], color='C3', lw=0.8)
ax[0].set_xlabel('inclination, Gaia DR4 AstroSpectroSB1 [deg]'); ax[0].set_ylabel('inclination, this work (P, e, T0 fixed) [deg]')
ax[0].set_title(f'(a) {len(g):,} systems; median |Δi| = {np.median(np.abs(g.inc - g.inclination)):.1f}°', fontsize=10)
sb = a[a.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])].drop_duplicates('source_id')
c = sb[sb.detected & (sb.frac_multipeak < 0.05) & (sb.plx_snr > 5) & (sb.spec_significance > 10) & (sb.abs_g0 > 2.0) & sb.m1.between(0.6, 2.5)]
ax[1].scatter(c.m2, c.ratio, s=1, color='0.6', rasterized=True, label='SB1, Sun-like/subgiant primary')
picks = {1583774486095457664: 'A', 5996887295822366976: 'B', 2067788919214102528: 'C'}
known = {1801110822095134848: 'El-Badry+24 NS', 2995961897685517312: 'El-Badry+24 NS'}
m1fix = {1583774486095457664: (1.38, 1.04, 0.07), 5996887295822366976: (1.29, 0.91, 0.09), 2067788919214102528: (1.32, 0.97, 0.055)}
for sid, lab in picks.items():
    m2, r, e = m1fix[sid]
    ax[1].errorbar(m2, r, yerr=e, fmt='o', color='C3', ms=5); ax[1].annotate(lab, (m2, r), xytext={'A': (8, 6), 'B': (-14, -12), 'C': (8, -14)}[lab], textcoords='offset points', color='C3', fontweight='bold')
for sid, lab in known.items():
    k = c[c.source_id == sid]
    if len(k): ax[1].plot(k.m2, k.ratio, 's', color='C0', ms=4, mfc='none', label=lab if sid == 1801110822095134848 else None)
mm = np.linspace(0.3, 2.5, 100)
ax[1].axhline(1, color='k', lw=0.6); ax[1].axvline(1.4, color='k', lw=0.6, ls=':')
ax[1].set_xlim(0.2, 2.5); ax[1].set_ylim(0, 1.6)
ax[1].set_xlabel('companion mass [Msun] (primary mass from photometry)'); ax[1].set_ylabel(r'$a_0 \sin i\,/\,(\varpi\, a_1 \sin i)$')
ax[1].set_title('(b) ratio = 1: companion emits no light', fontsize=10); ax[1].legend(loc='lower left', fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=160)
print('saved', out)
