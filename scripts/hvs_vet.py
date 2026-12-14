"""Vet fast-star candidates (hvs_search.py output) with the per-transit RVs (stream_rvs.py summary).

A believable fast star needs: a clean parallax, a combined RV that the individual transits agree
with (several valid epochs, small scatter, epoch mean close to the catalogue RV), and a spectrum
the RV pipeline handles (not very hot, not extremely red). Prints the ranked list.
Usage: hvs_vet.py DATA hvs_all.parquet rvs_summary_dir OUT.csv
"""
import sys
import numpy as np, pandas as pd, pyarrow.dataset as ds

D, HVS, SUMM, OUT = sys.argv[1:5]
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)
r = pd.read_parquet(HVS)
bias = r.tentative_parallax_bias.fillna(-0.02)
r['poe'] = (r.parallax - bias) / r.parallax_error
r['vtan'] = 4.74047 * np.hypot(r.pmra, r.pmdec) / (r.parallax - bias)
c = r[(r.poe > 5) & (r.ruwe < 1.4) & (r.ipd_frac_multi_peak <= 2) & (r.v_p50 > 450)].copy()
s = ds.dataset(SUMM).to_table(filter=ds.field('source_id').isin(c.source_id.values)).to_pandas().add_prefix('ep_').rename(columns={'ep_source_id': 'source_id'})
c = c.merge(s, on='source_id', how='left')
c['ep_dv'] = c.ep_rv_mean - c.radial_velocity
c['rv_epochs_ok'] = (c.ep_n >= 5) & (c.ep_chi2_red < 5) & (np.abs(c.ep_dv) < 3 * np.maximum(c.ep_err_med / np.sqrt(c.ep_n), 1)) & (c.ep_frac_sb2 < 0.2)
c['spec_ok'] = (c.teff.fillna(5000) < 7500) & (c.bp_rp < 3.5)
c['tier'] = np.select([c.rv_epochs_ok & c.spec_ok & (c.p_unbound > 0.5), c.rv_epochs_ok & c.spec_ok & (c.p_unbound_497 > 0.5), c.rv_epochs_ok & c.spec_ok],
                      ['unbound', 'unbound_lowvesc', 'fast_bound'], 'unreliable')
print('candidates with clean astrometry and v>450:', len(c), '| with epoch RVs:', int(c.ep_n.notna().sum()))
print(c.tier.value_counts().to_string())
cols = ['source_id', 'tier', 'phot_g_mean_mag', 'grvs_mag', 'bp_rp', 'teff', 'logg', 'mh', 'poe', 'dist_p50', 'radial_velocity', 'radial_velocity_error',
        'ep_n', 'ep_rv_mean', 'ep_chi2_red', 'ep_ptp', 'ep_err_med', 'vtan', 'v_p16', 'v_p50', 'v_p84', 'vesc_p50', 'p_unbound', 'p_unbound_497', 'r_gc_p50', 'cos_radial', 'ruwe', 'ra', 'dec']
o = c[c.tier != 'unreliable'].sort_values('v_p50', ascending=False)
print(o[cols].head(80).round(2).to_string(index=False))
c.sort_values('v_p50', ascending=False).to_csv(OUT, index=False)
