"""Target list for the epoch-astrometry stream: every NSS two-body source, the official BH
candidates, and RV-variable stars from all_source_rvs that have no orbital solution."""
import glob, sys
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq, pyarrow.compute as pc
D = sys.argv[1] if len(sys.argv) > 1 else 'data'
nss = pq.read_table(f'{D}/derived_nss_orbits.parquet', columns=['source_id', 'solution_type']).to_pandas()
bh = pd.concat(pq.read_table(f, columns=['source_id']).to_pandas() for f in glob.glob(f'{D}/Performance_verification/BhTwoBodyOrbit/data/**/*.parquet', recursive=True))
cols = ['source_id', 'rv_nb_transits', 'rv_amplitude_robust', 'rv_chisq_pvalue', 'rv_renormalised_gof', 'grvs_mag',
        'radial_velocity_single_error', 'rv_assumed_sb2', 'fraction_double_lined', 'rv_std_dev_robust', 'rv_mean_of_errors_robust',
        'rv_nb_stat_transits_robust', 'rv_template_teff', 'rv_expected_sig_to_noise', 'rv_uwe_robust']
files = glob.glob(f'{D}/All-source/AllSourceRvs/data/**/*.parquet', recursive=True)
d = ds.dataset(files)
filt = (pc.field('rv_nb_stat_transits_robust') >= 8) & (pc.field('rv_amplitude_robust') > 15)
rv = d.to_table(columns=cols, filter=filt).to_pandas()
print('all_source_rvs rows', d.count_rows(), '| nstat>=8 & amp_robust>15:', len(rv), flush=True)
snr = rv.rv_std_dev_robust / rv.rv_mean_of_errors_robust
rv['var_snr'] = snr
print(rv[['rv_nb_stat_transits_robust', 'rv_amplitude_robust', 'rv_chisq_pvalue', 'rv_uwe_robust', 'var_snr', 'grvs_mag']].describe().round(3).to_string())
sel = rv[(rv.rv_uwe_robust > 3) & (rv.rv_chisq_pvalue < 1e-3)]
print('uwe_robust>3 & p<1e-3:', len(sel), '| of which without NSS two-body solution:', (~sel.source_id.isin(nss.source_id)).sum())
for amp in (15, 30, 50, 100):
    s2 = sel[sel.rv_amplitude_robust > amp]
    print(' amp >', amp, len(s2), 'no NSS:', (~s2.source_id.isin(nss.source_id)).sum())
sel.to_parquet(f'{D}/derived_rv_variables.parquet')
targets = np.unique(np.concatenate([nss.source_id.values, bh.source_id.values, sel.source_id.values]).astype(np.int64))
np.save(f'{D}/targets_v1.npy', targets)
print('targets', len(targets))
