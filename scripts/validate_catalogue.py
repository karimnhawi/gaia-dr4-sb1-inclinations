"""Validation numbers for the SB1 inclination catalogue (written to VALIDATION.txt in the release).

1. Fixed-period fits of DR4 epoch astrometry against the published DR4 AstroSpectroSB1 solutions.
2. Recovery of known compact-object systems in the SB1 lane.
usage: validate_catalogue.py DATA_DIR > VALIDATION.txt
"""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

D = sys.argv[1] if len(sys.argv) > 1 else 'data'
a = pd.read_parquet(f'{D}/anchored_all.parquet')
x = a[(a.solution_type == 'AstroSpectroSB1') & a.detected & (a.frac_multipeak < 0.05)].drop_duplicates('source_id')
o = pq.read_table(f'{D}/derived_nss_orbits.parquet', columns=['source_id', 'solution_type', 'inclination', 'semi_major_axis']).to_pandas()
o = o[o.solution_type == 'AstroSpectroSB1'].drop_duplicates('source_id')
g = x.merge(o[['source_id', 'inclination', 'semi_major_axis']], on='source_id')
g = g[np.isfinite(g.inclination) & np.isfinite(g.semi_major_axis)]
r = g.a0 / g.semi_major_axis
di = np.abs(g.inc - g.inclination)
print('Validation 1: fixed-period fit of DR4 epoch astrometry vs the published DR4 AstroSpectroSB1 solutions')
print('  systems compared:', len(g))
print('  a0 (ours / Gaia) percentiles 5/16/50/84/95:', np.quantile(r, [.05, .16, .5, .84, .95]).round(3).tolist())
print('  |inclination difference| deg, percentiles 50/84/95:', np.quantile(di, [.5, .84, .95]).round(2).tolist())
print('  same side of 90 deg:', round(float(np.mean((g.inc < 90) == (g.inclination < 90))), 4))
print('  photocentre/velocity ratio median for these:', round(float(np.nanmedian(g.ratio)), 3))
sb = a[a.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])].drop_duplicates('source_id')
print('Validation 2: known compact-object systems in the SB1 lane')
for sid, name in [(5870569352746779008, 'Gaia BH2'), (6081751760764752640, 'Gaia DR4 BH (P=1.88 d)'),
                  (1801110822095134848, 'El-Badry+24 NS candidate'), (2995961897685517312, 'El-Badry+24 NS candidate')]:
    s = sb[sb.source_id == sid]
    if len(s):
        s = s.iloc[0]
        print(f'  {name} {sid}: detected={bool(s.detected)} inc={s.inc:.1f} ratio={s.ratio:.3f} [{s.ratio_p16:.3f},{s.ratio_p84:.3f}] m2_floor={s.m2_floor:.2f}')
    else:
        print(f'  {name} {sid}: not in SB1 lane')
