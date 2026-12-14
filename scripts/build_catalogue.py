"""Catalogue: astrometric inclinations and photocentre/velocity-orbit ratios for Gaia DR4 binaries that
have only a single-lined spectroscopic orbit (SB1 family), from a fixed-period fit of DR4 epoch astrometry.

usage: build_catalogue.py DATA_DIR OUT_DIR
"""
import sys, os, numpy as np, pandas as pd
D, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True)
a = pd.read_parquet(f'{D}/anchored_all.parquet')
sb = a[a.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])].drop_duplicates('source_id').copy()
sb['clean'] = (sb.detected & (sb.frac_multipeak < 0.05) & (sb.plx_snr > 4) & (sb.spec_significance > 8)
               & ((sb.domega < 30) | (sb.eccentricity < 0.1)))
keep = {
    'source_id': 'Gaia DR4 source_id', 'solution_type': 'DR4 NSS spectroscopic solution type', 'ra': 'deg', 'dec': 'deg', 'g_mag': 'Gaia G',
    'period': 'd, DR4 NSS (held fixed)', 'eccentricity': 'DR4 NSS (held fixed)', 'K1': 'km/s, DR4 NSS', 'spec_significance': 'DR4 NSS significance',
    'f_spec': 'Msun, spectroscopic mass function from P, e, K1', 'n': 'number of binned astrometric transits used',
    'chi2_single': 'chi2 of 5-parameter single-star model', 'chi2_orbit': 'chi2 with the orbit (P, e, T0 fixed)', 'dchi2': 'chi2_single - chi2_orbit',
    'ti_stat': 'significance statistic of the 4 Thiele-Innes constants', 'plx': 'mas, parallax from the orbit fit', 'plx_err': 'mas',
    'plx_corr': 'mas, plx - tentative_parallax_bias', 'a0': 'mas, photocentre semi-major axis', 'a0_p16': 'mas', 'a0_p84': 'mas',
    'inc': 'deg, orbital inclination', 'inc_p16': 'deg', 'inc_p84': 'deg', 'sini_p16': '', 'sini_p50': '', 'sini_p84': '',
    'omega_astro': 'deg, argument of periastron from astrometry (mod 180)', 'omega_spec': 'deg, DR4 NSS', 'domega': 'deg, difference mod 180',
    'a1sini_au': 'AU, from K1, P, e', 'ratio': 'a0 sin i / (plx_corr a1 sin i); 1 = dark companion', 'ratio_p16': '', 'ratio_p84': '',
    'm2_floor': 'Msun, f_spec / sin^3 i at the sin i 84th percentile: companion mass floor for any primary mass',
    'm2_floor_best': 'Msun, f_spec / sin^3 i at the median sin i', 'frac_multipeak': 'fraction of transits with multi-peak IPD',
    'excess_noise': 'mas', 'detected': 'ti_stat > 35 and dchi2 > 30', 'clean': 'detected, frac_multipeak<0.05, plx_corr/plx_err>4, spec_significance>8, periastron angles agree',
}
cat = sb[[c for c in keep if c in sb.columns]].sort_values('source_id')
cat.to_parquet(f'{O}/dr4_sb1_astrometric_inclinations.parquet', index=False)
cat.to_csv(f'{O}/dr4_sb1_astrometric_inclinations.csv.gz', index=False, float_format='%.6g')
with open(f'{O}/COLUMNS.md', 'w') as f:
    f.write('| column | meaning |\n|---|---|\n' + ''.join(f'| {k} | {v} |\n' for k, v in keep.items() if k in cat.columns))
print('rows', len(cat), '| detected', int(cat.detected.sum()), '| clean', int(cat.clean.sum()))
c = cat[cat.clean]
print('clean: inclination error (p84-p16)/2 median %.2f deg; ratio quantiles 5/25/50/75/95:' % np.median((c.inc_p84 - c.inc_p16) / 2), np.quantile(c.ratio, [.05, .25, .5, .75, .95]).round(3).tolist())
print('clean: period range %.1f - %.0f d, G %.1f - %.1f' % (c.period.min(), c.period.max(), c.g_mag.min(), c.g_mag.max()))
