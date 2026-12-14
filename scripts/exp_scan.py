"""Does a scan-angle-harmonic model (no time dependence) explain the signal as well as an orbit?"""
import sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import io, orbit
from bhsearch.orbit import Epochs, YEAR

def scan_chi2(ep, ks=(2, 3, 4)):
    base = orbit._base_design(ep)
    cols = [f(k * ep.theta) for k in ks for f in (np.cos, np.sin)]
    D = np.column_stack([base] + cols)
    return orbit._wls(D, ep.w, ep.sig)[1]

def stats(ep):
    b5, c5, _ = orbit.fit_single(ep)
    span = ep.t.max() - ep.t.min()
    periods = 1.0 / np.arange(1.0 / (1.6 * span), 1.0 / 10.0, 0.2 / span)
    pg = orbit.circular_periodogram(ep, periods)
    i = np.argmin(pg)
    cs = scan_chi2(ep)
    # orbit + scan harmonics together: does the orbit still add anything?
    f = orbit.fit_anchored(ep, periods[i], 0, 0, n_mc=0)
    return dict(n=len(ep), chi2_5=c5, chi2_circ=pg[i], chi2_scan=cs, P=periods[i], var_circ=1 - pg[i] / c5, var_scan=1 - cs / c5,
                a0=f['a0'], plx=f['parallax'], plx_err=f['parallax_err'])

eps = io.epochs_by_source(pq.read_table('data/_cache/validate_epochs.parquet'))
bh = pd.DataFrame([dict(source_id=s, **stats(e)) for s, e in eps.items()])
print('KNOWN BLACK HOLES'); print(bh[['source_id', 'n', 'P', 'var_circ', 'var_scan', 'a0', 'plx']].round(3).to_string(index=False))
f = sorted(glob.glob('data/epochs_astro/*_000_001_001.parquet'))[0]
t = pq.read_table(f).to_pandas(); rows = []
for sid, g in list(t.groupby('source_id'))[:600]:
    if len(g) < 25: continue
    g = g.sort_values('t')
    ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values)
    rows.append(dict(source_id=sid, g=g.g_mag.median(), en=g.excess_noise.iloc[0], mp=g.multipeak.mean(), **stats(ep)))
d = pd.DataFrame(rows)
d['fm'] = (d.a0 / d.plx.clip(lower=1e-3)) ** 3 / (d.P / YEAR) ** 2
print('RANDOM EXCESS-NOISE SAMPLE', len(d))
print(d[['var_circ', 'var_scan', 'mp', 'en', 'P', 'fm']].describe().round(3).to_string())
big = d[(d.var_circ > 0.4)]
print('var_circ>0.4:', len(big), '| of those var_scan>0.3:', (big.var_scan > 0.3).sum(), '| multipeak>0.05:', (big.mp > 0.05).sum(), '| either:', ((big.var_scan > 0.3) | (big.mp > 0.05)).sum())
clean = big[(big.var_scan < 0.3) & (big.mp < 0.05)]
print('clean orbits:', len(clean), 'fm quantiles', clean.fm.quantile([.1, .5, .9, .99]).round(3).tolist(), '| fm>1:', (clean.fm > 1).sum(), 'of which plx/err>5:', ((clean.fm > 1) & (clean.plx / clean.plx_err > 5)).sum())
print(clean[clean.fm > 1][['source_id', 'g', 'en', 'mp', 'n', 'P', 'var_circ', 'var_scan', 'a0', 'plx', 'plx_err', 'fm']].round(3).head(25).to_string(index=False))
print('period histogram of var_circ>0.4 & (scan or mp):'); print(np.histogram(np.log10(big[(big.var_scan > 0.3) | (big.mp > 0.05)].P), bins=np.arange(1, 3.7, 0.25))[0])
print('period histogram of clean:'); print(np.histogram(np.log10(clean.P), bins=np.arange(1, 3.7, 0.25))[0])
