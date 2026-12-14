import sys, time, glob, cProfile, pstats, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.argv = ['x', 'data/epochs_astro', 'data/fits_test']
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
import importlib.util
spec = importlib.util.spec_from_file_location('fs', __file__.rsplit('/', 1)[0] + '/fit_sweep.py'); fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
from bhsearch.orbit import Epochs
f = sorted(glob.glob('data/epochs_astro/*_000_001_001.parquet'))[0]
t = pq.read_table(f).to_pandas(); fs.nss_spec()
groups = [(sid, g.sort_values('t')) for sid, g in t.groupby('source_id') if len(g) >= 25][:1500]
def run():
    out = []; nt = 0; na = 0
    for sid, g in groups:
        ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values, g_mag=float(np.nanmedian(g.g_mag.values)))
        ep.excess_noise = float(g.excess_noise.values[0]); ep.frac_multipeak = float(g.multipeak.mean()); ep.frac_blended = float(g.blended.mean())
        r, an = fs.do_source(int(sid), ep, fs.spec_rows_for(int(sid)))
        nt += 'P' in r[0]; na += len(an); out += r
    return out, nt, na
t0 = time.time(); pr = cProfile.Profile(); pr.enable(); out, nt, na = run(); pr.disable()
print(f'{len(groups)} sources in {time.time()-t0:.1f}s; full fits {nt}; anchored {na}')
pstats.Stats(pr).sort_stats('cumulative').print_stats(4)
df = pd.DataFrame(out); print(df[['n', 'g_mag', 'excess_noise', 'circ_P', 'circ_dchi2', 'circ_a0', 'circ_fm_lo', 'circ_var_explained', 'P', 'e', 'a0', 'fm']].describe().round(3).to_string())

# recall on the published black holes
from bhsearch import io
eps = io.epochs_by_source(pq.read_table('data/_cache/validate_epochs.parquet'))
hit = 0
for sid, ep in eps.items():
    ep.excess_noise = 0.0; ep.frac_multipeak = 0.0; ep.frac_blended = 0.0
    r, _ = fs.do_source(sid, ep, None); r = r[0]
    hit += 'P' in r
    print(sid, 'trigger' if 'P' in r else 'MISS   ', f"circP={r['circ_P']:.1f} dchi2={r['circ_dchi2']:.0f} var={r['circ_var_explained']:.2f} fm_lo={r['circ_fm_lo']:.2f} fm_lo_max={r['circ_fm_lo_max']:.2f}", f"P={r.get('P', np.nan):.1f} fm={r.get('fm', np.nan):.2f}")
print('recall', hit, '/', len(eps))
