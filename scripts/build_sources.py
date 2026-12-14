"""Compact source-property table (all 84M DR4 sources with a radial velocity)."""
import glob, sys
import numpy as np, pyarrow as pa, pyarrow.dataset as ds, pyarrow.parquet as pq
D = sys.argv[1] if len(sys.argv) > 1 else 'data'
f32 = ['parallax', 'parallax_error', 'tentative_parallax_bias', 'pmra', 'pmdec', 'ruwe', 'astrometric_excess_noise', 'ipd_frac_multi_peak',
       'ipd_gof_harmonic_amplitude', 'ipd_frac_odd_win', 'phot_g_mean_mag', 'bp_rp', 'radial_velocity', 'radial_velocity_error',
       'rv_renormalised_gof', 'grvs_mag', 'fraction_double_lined', 'distance_gspphot', 'teff', 'logg', 'mh', 'ag', 'ebpminrp', 'l', 'b',
       'phot_variable_score', 'vbroad']
other = ['source_id', 'ra', 'dec', 'rv_nb_transits', 'astrometric_params', 'visibility_periods_used', 'rv_assumed_sb2', 'phot_variable_flag', 'phot_variable_best_class', 'blended']
files = sorted(glob.glob(f'{D}/GaiaSourceWithRv/data/**/*.parquet', recursive=True))
w = None; n = 0
for i in range(0, len(files), 40):
    t = ds.dataset(files[i:i + 40]).to_table(columns=other + f32)
    for c in f32:
        t = t.set_column(t.schema.get_field_index(c), c, t[c].cast(pa.float32()))
    if w is None:
        w = pq.ParquetWriter(f'{D}/derived_sources_rv.parquet', t.schema, compression='zstd')
    w.write_table(t); n += t.num_rows
    print(i, n, flush=True)
w.close(); print('DONE', n)
