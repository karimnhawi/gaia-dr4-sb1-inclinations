"""Compare refit_high_e.py output with the original fits.

usage: refit_compare.py DATA REFIT_DIR
Prints: control reproduction (must be exact up to float noise), and how the anchored and blind
results moved for the high-e sources. Writes REFIT_DIR/compare_anch.parquet and compare_blind.parquet.
"""
import glob, json, os, sys
import numpy as np, pandas as pd

D, R = sys.argv[1:3]
sel = json.load(open(os.path.join(R, 'selection.json')))
control = set(sel['control'])


def load(pattern):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


new_f, new_a = load(f'{R}/fit_*.parquet'), load(f'{R}/anch_*.parquet')
refit_ids = set(new_f.source_id)
regions = {os.path.basename(f)[4:-8] for f in glob.glob(f'{R}/fit_*.parquet')}
src = f'{D}/fits_pre_kfix' if os.path.isdir(f'{D}/fits_pre_kfix') and os.listdir(f'{D}/fits_pre_kfix') else f'{D}/fits'
old_f = pd.concat([pd.read_parquet(f'{src}/fit_{r}.parquet') for r in regions if os.path.exists(f'{src}/fit_{r}.parquet')], ignore_index=True)
old_a = pd.concat([pd.read_parquet(f'{src}/anch_{r}.parquet') for r in regions if os.path.exists(f'{src}/anch_{r}.parquet')], ignore_index=True)
old_f = old_f[old_f.source_id.isin(refit_ids)]
old_a = old_a[old_a.source_id.isin(refit_ids)]
print(f'refit sources {len(refit_ids)} (controls {len(control & refit_ids)}) | blind rows old {len(old_f)} new {len(new_f)} | anchored rows old {len(old_a)} new {len(new_a)}')

# ---- anchored: key (source_id, solution_type, period)
ka = ['source_id', 'solution_type', 'period']
ca = ['chi2_orbit', 'dchi2', 'ti_stat', 'a0', 'inc', 'plx', 'ratio', 'sini_p50']
m = old_a[ka + ['eccentricity'] + ca].merge(new_a[ka + ca], on=ka, suffixes=('_old', '_new'))
m['control'] = m.source_id.isin(control)
for c in ca:
    m[f'r_{c}'] = (m[f'{c}_new'] - m[f'{c}_old']) / np.maximum(np.abs(m[f'{c}_old']), 1e-9)
m.to_parquet(f'{R}/compare_anch.parquet')
ctl = m[m.control]
print(f'\nANCHORED controls ({len(ctl)} rows): max |relative change| ' + ', '.join(f'{c} {np.nanmax(np.abs(ctl["r_" + c])):.1e}' for c in ca))
for lo, hi in [(0.9, 0.95), (0.95, 0.99)]:
    h = m[(~m.control) & (m.eccentricity > lo) & (m.eccentricity <= hi)]
    if not len(h):
        continue
    big = h[np.abs(h.r_chi2_orbit) > 1e-3]
    print(f'ANCHORED e in ({lo},{hi}]: {len(h)} rows; chi2_orbit changed >0.1% in {len(big)}; '
          f'median chi2_orbit new/old {np.nanmedian(h.chi2_orbit_new / h.chi2_orbit_old):.3f}, min {np.nanmin(h.chi2_orbit_new / h.chi2_orbit_old):.3f}')
    for c in ['dchi2', 'a0', 'inc', 'ratio']:
        q = np.nanpercentile(np.abs(h[f'r_{c}']), [50, 90, 100])
        print(f'   |rel change| {c}: median {q[0]:.2e}, 90% {q[1]:.2e}, max {q[2]:.2e}')
det_old = (m.ti_stat_old > 35) & (m.dchi2_old > 30)
det_new = (m.ti_stat_new > 35) & (m.dchi2_new > 30)
print(f'ANCHORED detected flag: gained {int((~det_old & det_new).sum())}, lost {int((det_old & ~det_new).sum())}')

# ---- blind
cb = ['P', 'e', 'a0', 'chi2', 'fm', 'plx', 'inc']
cb = [c for c in cb if c in old_f.columns and c in new_f.columns]
b = old_f[['source_id'] + cb].merge(new_f[['source_id'] + cb], on='source_id', suffixes=('_old', '_new'))
b['control'] = b.source_id.isin(control)
b.to_parquet(f'{R}/compare_blind.parquet')
bc = b[b.control & b.P_old.notna()]
print(f'\nBLIND controls with a full fit ({len(bc)}): max |relative change| ' +
      ', '.join(f'{c} {np.nanmax(np.abs((bc[c + "_new"] - bc[c + "_old"]) / np.maximum(np.abs(bc[c + "_old"]), 1e-9))):.1e}' for c in cb))
h = b[(~b.control) & b.P_old.notna()]
dchi = h.chi2_new - h.chi2_old
print(f'BLIND high-e ({len(h)} with an old full fit): chi2 lower by >1 in {int((dchi < -1).sum())}, higher by >1 in {int((dchi > 1).sum())}, '
      f'unchanged within 1 in {int((np.abs(dchi) <= 1).sum())}')
print(f'   P changed >1%: {int((np.abs(h.P_new / h.P_old - 1) > 0.01).sum())}; e now < 0.9: {int((h.e_new < 0.9).sum())}; '
      f'fm changed >10%: {int((np.abs(h.fm_new / h.fm_old - 1) > 0.1).sum())}')
