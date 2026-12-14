"""Refit the published Gaia DR4 black-hole orbits from raw epoch astrometry and compare."""
import glob, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4, io, orbit

D = sys.argv[1] if len(sys.argv) > 1 else 'data'
bh = pd.concat(pq.read_table(f).to_pandas() for f in glob.glob(f'{D}/Performance_verification/BhTwoBodyOrbit/data/**/*.parquet', recursive=True))
sel = bh[(bh.confidence_level == 1) & (bh.phot_g_mean_mag < 16)].sort_values('phot_g_mean_mag')
print(len(bh), 'candidates;', len(sel), 'solid with G<16', flush=True)
t0 = time.time()
tab = gdr4.fetch_sources(gdr4.EPOCH_ASTROMETRY, sel.source_id.tolist(), columns=io.ASTRO_COLUMNS)
pq.write_table(tab, f'{D}/_cache/validate_epochs.parquet')
print('fetched', tab.num_rows, 'transit rows in', round(time.time() - t0), 's', flush=True)
eps = io.epochs_by_source(tab)
rows = []
for _, r in sel.iterrows():
    ep = eps.get(int(r.source_id))
    if ep is None:
        print(r.gaia_black_hole_name, 'no epoch data'); continue
    t1 = time.time(); fit = orbit.fit_orbit(ep)
    x = fit.extra
    rows.append(dict(name=r.gaia_black_hole_name, G=round(r.phot_g_mean_mag, 1), n=len(ep), type=r.solution_type[:5],
                     P_pub=round(r.period, 1), P=round(fit.P, 1), e_pub=round(r.eccentricity, 2), e=round(fit.e, 2),
                     a0_pub=round(r.semi_major_axis, 3), a0=round(fit.a0, 3), a0_err=round(x.get('a0_err', np.nan), 3),
                     plx_pub=round(r.parallax, 3), plx=round(fit.parallax, 3),
                     fm_pub=round(r.mass_function_astro, 2), fm=round(fit.mass_function, 2),
                     fm16=round(x.get('fm_p16', np.nan), 2), fm84=round(x.get('fm_p84', np.nan), 2),
                     dchi2=round(x['chi2_single_scaled'] - fit.chi2), jit=round(fit.jitter, 3), sec=round(time.time() - t1, 1)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(df.to_string(index=False))
ok = (np.abs(np.log(df.P / df.P_pub)) < 0.05)
print('period recovered within 5%:', int(ok.sum()), 'of', len(df))
