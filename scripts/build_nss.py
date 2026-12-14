"""Consolidate the DR4 NSS two-body table into one compact file with derived quantities."""
import glob, sys
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq
D = sys.argv[1] if len(sys.argv) > 1 else 'data'
cols = ['source_id', 'solution_type', 'period', 'period_error', 't_periastron', 'eccentricity', 'eccentricity_error',
        'arg_periastron', 'inclination', 'semi_major_axis', 'semi_major_axis_error', 'parallax', 'parallax_error',
        'significance', 'gof', 'astrometric_jitter', 'ref_flux_g', 'semi_amplitude_primary', 'semi_amplitude_primary_error',
        'center_of_mass_velocity', 'mass_function', 'rv_n_good_obs_primary', 'astrometric_n_good_obs_al', 'flags',
        'a_thiele_innes', 'b_thiele_innes', 'f_thiele_innes', 'g_thiele_innes', 'conf_spectro_period', 'tuwe']
parts = []
for sub in ('NssTwoBodyOrbit', 'NssTwoBodyOrbitSupp'):
    files = glob.glob(f'{D}/Non-single_stars/{sub}/data/**/*.parquet', recursive=True)
    t = ds.dataset(files).to_table(columns=cols).to_pandas()
    t['supp'] = sub.endswith('Supp'); parts.append(t); print(sub, len(t), flush=True)
n = pd.concat(parts, ignore_index=True)
yr = n.period / 365.25
n['fm_astro'] = (n.semi_major_axis / n.parallax) ** 3 / yr ** 2
n['a1sini_au'] = 9.1913e-5 * n.semi_amplitude_primary * n.period * np.sqrt(1 - n.eccentricity ** 2)
n['g_mag'] = -2.5 * np.log10(n.ref_flux_g) + 25.6874
m = pd.concat(pq.read_table(f).to_pandas() for sub in ('NssMasses', 'NssMassesSupp') for f in glob.glob(f'{D}/Non-single_stars/{sub}/data/**/*.parquet', recursive=True))
print('masses', len(m), m.combination_method.value_counts().to_dict(), flush=True)
m.to_parquet(f'{D}/derived_nss_masses.parquet')
n.to_parquet(f'{D}/derived_nss_orbits.parquet')
pd.set_option('display.width', 220)
print(n.groupby(['solution_type', 'supp']).size())
print('G mag availability', n.g_mag.notna().mean())
for typ in ('Orbital', 'OrbitalPoorlyConstrained', 'OrbitalAlternative', 'AstroSpectroSB1'):
    s = n[n.solution_type == typ]
    print(typ, 'n', len(s), '| fm>0.5:', (s.fm_astro > 0.5).sum(), 'fm>1:', (s.fm_astro > 1).sum(), 'fm>2:', (s.fm_astro > 2).sum(),
          '| G<16 & fm>1:', ((s.fm_astro > 1) & (s.g_mag < 16)).sum(), '| median plx/err', round((s.parallax / s.parallax_error).median(), 1),
          'median sig', round(s.significance.median(), 1), 'period pct', np.round(np.nanpercentile(s.period, [5, 50, 95])).tolist())
sb = n[n.solution_type == 'SB1']
print('SB1', len(sb), 'parallax available', sb.parallax.notna().mean(), 'G available', sb.g_mag.notna().mean())
print(' sig>20 & nobs>=15:', ((sb.significance > 20) & (sb.rv_n_good_obs_primary >= 15)).sum())
print(' period pct', np.nanpercentile(sb.period, [1, 10, 50, 90, 99]).round(1).tolist())
print(' mass_function pct', np.nanpercentile(sb.mass_function, [50, 90, 99, 99.9]).round(3).tolist(), ' >0.5:', (sb.mass_function > 0.5).sum(), '>1:', (sb.mass_function > 1).sum())
