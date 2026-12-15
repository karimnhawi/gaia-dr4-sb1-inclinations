"""Figure for the HESS J0632+057 note: (a) periodogram of the Gaia epochs against comparison stars,
(b) posterior of the companion mass."""
import sys, glob, warnings
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/grb')
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
out = sys.argv[1]
SID = 3131822364779745536
target = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[SID]
span = target.t.max() - target.t.min()
periods = 1.0 / np.arange(1.0 / 1500, 1.0 / 60, 0.1 / span)


def pgram(ep):
    _, c5, _ = orbit.fit_single(ep)
    c9 = orbit.circular_periodogram(ep, periods)
    return (c5 - c9) / np.maximum(c9 / (len(ep) - 9), 1.0)


meta = pd.read_csv(f'{D}/comparison_gaia.csv').set_index('source_id')
t = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f'{D}/groups/*.parquet'))], promote_options='default')
eps = {s: e for s, e in io.epochs_by_source(t).items() if s != SID and len(e) >= 60 and 8.0 <= e.g_mag <= 10.0
       and s in meta.index and meta.ruwe[s] < 1.2 and meta.nss[s] == 0}
comp = np.array([pgram(e) for e in eps.values()])
pt = pgram(target)
near_year = np.abs(periods - 365.25) < 25          # degenerate with parallax
pt_m = np.where(near_year, np.nan, pt); comp_m = np.where(near_year[None], np.nan, comp)

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
a = ax[0]
a.fill_between(periods, np.nanpercentile(comp_m, 50, axis=0), np.nanpercentile(comp_m, 99, axis=0), color='0.8', lw=0, label=f'{len(comp)} bright single stars within 3.3°: median to 99th percentile')
a.plot(periods, np.nanmax(comp_m, axis=0), color='0.6', lw=0.5, label='their maximum')
a.plot(periods, pt_m, color='k', lw=1.1, label='HESS J0632+057')
a.axvline(317.3, color='C3', lw=0.9, ls='--'); a.text(309, 0.69, 'X-ray period', color='C3', fontsize=8, transform=a.get_xaxis_transform(), va='top', ha='right')
a.axvspan(340.25, 390.25, color='w', zorder=3); a.text(365.25, 0.5, '1 yr', rotation=90, fontsize=7, color='0.4', transform=a.get_xaxis_transform(), ha='center', va='center', zorder=4)
a.set_xscale('log'); a.set_xlim(60, 1500); a.set_ylim(0, 58)
a.set_xticks([60, 100, 200, 317.3, 500, 1000]); a.set_xticklabels(['60', '100', '200', '317', '500', '1000'])
a.set_xlabel('trial period [d]'); a.set_ylabel(r'$\Delta\chi^2$ of a circular orbit over a single star (scaled)')
a.set_title('(a) Gaia DR4 epoch astrometry', fontsize=10); a.legend(fontsize=7.5, loc='upper left', framealpha=1)

b = ax[1]
runs = [('gaia', 'Gaia alone', 'k', '-'), ('cc', 'Gaia + SALT cross-correlation', 'C0', '--'), ('voigt', 'Gaia + SALT Balmer wings', 'C1', ':')]
bins = np.linspace(0, 5, 76)
for key, lab, col, ls in runs:
    try:
        z = np.load(f'{D}/joint_{key}_hi.npz' if key == 'gaia' else f'{D}/joint_{key}.npz')
    except FileNotFoundError:
        continue
    q = np.percentile(z['m2'], [16, 50, 84])
    b.hist(z['m2'], bins=bins, density=True, histtype='step', color=col, ls=ls, lw=1.3, label=f'{lab}: ${q[1]:.1f}^{{+{q[2]-q[1]:.1f}}}_{{-{q[1]-q[0]:.1f}}}\\,M_\\odot$')
b.axvspan(1.1, 2.3, color='0.9', lw=0, zorder=0); b.text(1.7, 0.97, 'neutron stars', fontsize=8, color='0.35', transform=b.get_xaxis_transform(), ha='center', va='top')
b.set_xlim(0, 5); b.set_xlabel(r'companion mass [$M_\odot$]'); b.set_ylabel('posterior density')
b.set_title('(b) Be star of 13.2–19 $M_\\odot$, dark companion', fontsize=10); b.legend(fontsize=7.5, loc='upper right', bbox_to_anchor=(1.0, 0.92))
fig.tight_layout(); fig.savefig(out, dpi=160)
if out.endswith('.pdf'): fig.savefig(out[:-4] + '.png', dpi=110)
j = np.nanargmax(pt_m)
print(f'saved {out}; target peak {pt_m[j]:.1f} at {periods[j]:.0f} d; comparison stars {len(comp)}; their max anywhere 60-1500 d: {np.nanmax(comp_m):.1f}; number of comparison stars whose own peak exceeds the target peak: {int((np.nanmax(comp_m, axis=1) >= pt_m[j]).sum())}')
m = (periods > 290) & (periods < 345)
print(f'  within 290-345 d: target max {np.nanmax(pt_m[m]):.1f}; comparison stars exceeding it: {int((np.nanmax(comp_m[:, m], axis=1) >= np.nanmax(pt_m[m])).sum())}')
