"""Neutron-star / massive white-dwarf lane: Sun-like or subgiant primaries with dark companions.

Uses the primary mass (m1) to get the companion mass (m2_lo, 1 sigma low side of sin i), then asks
whether a single main-sequence star, or an equal pair, of that mass would give more G light than the
photocentre-to-velocity ratio allows. Outputs a candidate list and, if quick.jsonl / photclass files
exist, joins them.

usage: ns_select.py DATA_DIR [anchored parquet]
"""
import sys, json, os, glob, numpy as np, pandas as pd
pd.set_option('display.width', 420); pd.set_option('display.max_rows', 300)
D = sys.argv[1]; fn = sys.argv[2] if len(sys.argv) > 2 else f'{D}/anchored_all.parquet'
a = pd.read_parquet(fn)
sb = a[a.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])].drop_duplicates('source_id')
g = sb[sb.detected & (sb.frac_multipeak < 0.05) & (sb.plx_snr > 5) & (sb.spec_significance > 10) & ((sb.domega < 30) | (sb.eccentricity < 0.1))]
_M = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0]); _G = np.array([8.6, 6.0, 4.8, 4.1, 3.0, 1.8, 1.0, 0.4, -0.3])
mg = lambda m: np.interp(m, _M, _G)
d = g[(g.abs_g0 > 2.0) & g.m1.between(0.6, 2.5)].copy()
sig = (d.ratio - d.ratio_p16).clip(lower=0.01)
d['beta_lim'] = (1 - (d.ratio - 2 * sig)).clip(0.01, 1)            # 2-sigma upper limit on companion light (q-term ignored: conservative for q>1)
d['beta_ms'] = (10 ** (-0.4 * (mg(d.m2_lo.clip(0.5, 4)) - d.abs_g0))).clip(upper=1)
d['beta_pair'] = (2 * 10 ** (-0.4 * (mg((d.m2_lo / 2).clip(0.5, 4)) - d.abs_g0))).clip(upper=1)
d['ms_excl'] = d.beta_ms > 1.5 * d.beta_lim
d['pair_excl'] = d.beta_pair > 1.5 * d.beta_lim
c = d[(d.m2_lo > 1.2) & (d.ratio_p84 > 0.85) & (d.ratio_p16 < 1.25) & d.ms_excl].copy()
c['ns_range'] = c.m2_lo > 1.4
print('clean SB1 detections', len(g), '| Sun-like/subgiant primaries', len(d), '| companion > 1.2 Msun, single MS excluded:', len(c),
      '| pair also excluded:', int(c.pair_excl.sum()), '| m2_lo > 1.4:', int(c.ns_range.sum()), '| not in known lists:', int((c.known_cats == '').sum()))
q = f'{D}/vet/quick.jsonl'
if os.path.exists(q):
    qq = pd.DataFrame([json.loads(l) for l in open(q)]).drop_duplicates('source_id', keep='last')
    c = c.merge(qq[['source_id', 'n_rv', 'rv_err_med', 'blind_P', 'blind_K', 'blind_chi2', 'chi2_const', 'pub_P', 'pub_K', 'null_frac', 'null_real', 'null_p99']], on='source_id', how='left')
    c['rv_ok'] = (np.abs(np.log(c.blind_P / c.pub_P)) < 0.01) & (c.blind_chi2 < 0.2 * c.chi2_const) & (c.rv_err_med < 0.25 * c.pub_K) & (np.abs(np.log(c.blind_K / c.pub_K)) < 0.2) & (c.n_rv >= 12)
    c['astro_ok'] = (c.null_frac < 0.005) & (c.null_real > 1.5 * c.null_p99)
pf = [x for x in glob.glob(f'{D}/vet/photclass_*.csv')]
if pf:
    p = pd.concat([pd.read_csv(x) for x in pf], ignore_index=True).drop_duplicates('source_id', keep='last')
    c = c.merge(p[['source_id', 'g_rms', 'g_a2', 'g_dip90', 'g_dip270']], on='source_id', how='left')
c = c.sort_values(['pair_excl', 'm2_lo'], ascending=False)
cols = [x for x in ['source_id', 'g_mag', 'period', 'eccentricity', 'K1', 'f_spec', 'inc', 'ratio', 'ratio_p16', 'ratio_p84', 'plx_corr', 'abs_g0', 'bp_rp0', 'm1', 'm2_lo', 'm2',
                    'beta_lim', 'beta_ms', 'beta_pair', 'pair_excl', 'rv_ok', 'astro_ok', 'g_a2', 'g_dip90', 'g_dip270', 'known_cats'] if x in c.columns]
print(c[cols].round(3).head(60).to_string(index=False))
c.to_csv(f'{D}/vet/ns_candidates.csv', index=False)
open(f'{D}/vet/ids_ns.txt', 'w').write('\n'.join(str(int(x)) for x in c.source_id))
