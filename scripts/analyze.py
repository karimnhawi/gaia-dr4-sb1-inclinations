"""Turn fit results into ranked compact-companion candidate tables.

Lane "blind":    orbits found from epoch astrometry alone (full eccentric fit).
Lane "anchored": published spectroscopic orbits whose astrometric wobble we measured with the
                 spectroscopic period held fixed, which gives the inclination and true mass.
"""
import glob, sys
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch.orbit import YEAR, dark_companion_mass

D = sys.argv[1] if len(sys.argv) > 1 else 'data'
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)

# main-sequence mass vs absolute G magnitude (approximate, solar metallicity)
_MG = np.array([-1.0, -0.5, 0.2, 0.8, 1.6, 2.5, 3.1, 3.8, 4.2, 4.67, 5.4, 5.9, 6.6, 7.6, 8.6, 9.3, 11.7])
_MS = np.array([5.0, 4.0, 3.0, 2.5, 2.0, 1.6, 1.4, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2])


def rough_m1(abs_g0, bp_rp0, logg):
    """Crude primary mass: main sequence from M_G, giants set to 1.2 Msun. Returns (m1, is_giant)."""
    ms = np.interp(abs_g0, _MG, _MS)
    # giants: clearly above the main sequence for their colour, or low logg
    ms_mg_at_colour = np.interp(bp_rp0, [0.0, 0.4, 0.8, 1.0, 1.4, 1.9, 2.5], [1.2, 2.8, 4.9, 5.8, 7.2, 8.7, 10.5])
    giant = (abs_g0 < ms_mg_at_colour - 1.5) | (np.nan_to_num(logg, nan=4.5) < 3.6)
    return np.where(giant, 1.2, ms), giant


def amrf_limits(alpha=3.5):
    """Largest A = (a0/plx) M1^(-1/3) P^(-2/3) reachable with a luminous companion:
    a single main-sequence star, and a close pair of equal main-sequence stars (triple)."""
    q = np.linspace(0.01, 3.0, 3000)
    def A(q, S):
        return q / (1 + q) ** (2 / 3) * np.abs(1 - S * (1 + q) / (q * (1 + S)))
    ms = A(q[q <= 1], q[q <= 1] ** alpha).max()
    qq = q[q <= 2]
    tr = A(qq, 2 * (qq / 2) ** alpha).max()
    return ms, tr


A_MS, A_TR = amrf_limits()
print(f'AMRF limits: single MS companion {A_MS:.3f}, hierarchical triple {A_TR:.3f}')

src = pq.read_table(f'{D}/derived_sources_rv.parquet').to_pandas().set_index('source_id').rename(columns={'pmra': 'cat_pmra', 'pmdec': 'cat_pmdec'})
known = pd.read_csv(f'{D}/known_candidates.csv')
kn = known.groupby('source_id').agg(known_cats=('catalogue', lambda x: '|'.join(sorted(set(x)))), known_kinds=('claimed_kind', lambda x: '|'.join(sorted(set(map(str, x))))))
nss = pq.read_table(f'{D}/derived_nss_orbits.parquet', columns=['source_id', 'solution_type', 'period', 'eccentricity', 'semi_major_axis', 'parallax', 'significance', 'fm_astro', 'semi_amplitude_primary', 'inclination']).to_pandas()
nss_types = nss.groupby('source_id').solution_type.agg(lambda x: '|'.join(sorted(set(x)))).rename('nss_types')
masses = pq.read_table(f'{D}/derived_nss_masses.parquet', columns=['source_id', 'm1', 'm1_lower', 'm1_upper', 'm2', 'fluxratio', 'combination_method', 'm1_ref']).to_pandas()
m1tab = masses.dropna(subset=['m1']).drop_duplicates('source_id').set_index('source_id')[['m1', 'm1_lower', 'm1_upper', 'm1_ref']].add_prefix('nss_')


def add_props(d):
    d = d.join(src, on='source_id').join(kn, on='source_id').join(nss_types, on='source_id').join(m1tab, on='source_id')
    d['known_cats'] = d.known_cats.fillna(''); d['nss_types'] = d.nss_types.fillna('')
    return d


def photometry(d, plx):
    dist = 1000.0 / plx.clip(lower=0.02)
    ag = d.ag.fillna(0.0); ebr = d.ebpminrp.fillna(0.0)
    d['abs_g0'] = d.phot_g_mean_mag - 5 * np.log10(dist) + 5 - ag
    d['bp_rp0'] = d.bp_rp - ebr
    m1r, giant = rough_m1(d.abs_g0.values, d.bp_rp0.fillna(0.8).values, d.logg.values)
    d['m1_rough'] = m1r; d['giant'] = giant
    d['m1'] = d.nss_m1.fillna(d.m1_rough)
    return d


# ------------------------------------------------------------------ blind lane
fits = pd.concat((pd.read_parquet(x) for x in glob.glob(f'{D}/fits/fit_*.parquet')), ignore_index=True)
print('regions fitted:', len(glob.glob(f'{D}/fits/fit_*.parquet')), '| sources:', len(fits), '| full fits:', int(fits.P.notna().sum()))
b = add_props(fits[fits.P.notna()].copy())
b['in_rv_table'] = b.phot_g_mean_mag.notna()
bias = b.tentative_parallax_bias.fillna(-0.02)
b['plx_corr'] = b.plx - bias
b['fm_corr'] = (b.a0 / b.plx_corr) ** 3 / (b.P / YEAR) ** 2
b['fm_lo'] = b.fm_p16 * (b.plx / b.plx_corr) ** 3
b = photometry(b, b.plx_corr)
b['A'] = (b.fm_corr / b.m1) ** (1 / 3)
b['A_lo'] = (b.fm_lo / b.m1) ** (1 / 3)
b['m2_dark'] = [dark_companion_mass(f, m) for f, m in zip(b.fm_corr, b.m1)]
b['m2_dark_lo'] = [dark_companion_mass(f, m) for f, m in zip(b.fm_lo, b.m1)]
b['plx_snr'] = b.plx / b.plx_err
b['orbit_vs_scan'] = b.chi2 / b.chi2_scan_scaled
b['cycles'] = b.span / b.P
b['q_ok'] = ((b.plx_snr > 5) & (b.e < 0.95) & (b.orbit_vs_scan < 0.5) & (b.frac_multipeak < 0.05) & (b.a0 / b.a0_err > 5)
             & (b.ipd_frac_multi_peak.fillna(0) <= 2) & (b.cycles > 0.7) & (b.fm_corr < 60))
print('\n=== BLIND LANE ===')
print('full fits', len(b), '| quality ok', int(b.q_ok.sum()), '| with NSS solution', int((b.nss_types != '').sum()))
cand = b[b.q_ok & (b.A_lo > A_TR) & (b.m2_dark_lo > 1.2)].sort_values('m2_dark_lo', ascending=False)
print('compact-companion candidates (A_lo > triple limit, M2 lower > 1.2):', len(cand), '| not in any known list:', int((cand.known_cats == '').sum()),
      '| no NSS two-body solution at all:', int((cand.nss_types == '').sum()))
cols = ['source_id', 'g_mag', 'n', 'P', 'e', 'a0', 'a0_err', 'plx_corr', 'plx_snr', 'fm_corr', 'fm_lo', 'm1', 'giant', 'm2_dark', 'm2_dark_lo', 'A', 'orbit_vs_scan',
        'jitter', 'ruwe', 'nss_types', 'known_cats']
print(cand[cols].round(3).head(60).to_string(index=False))
cand.to_csv(f'{D}/candidates_blind.csv', index=False)
b.to_parquet(f'{D}/blind_all.parquet')

# ------------------------------------------------------------------ anchored lane
an = pd.concat((pd.read_parquet(x) for x in glob.glob(f'{D}/fits/anch_*.parquet')), ignore_index=True)
an = add_props(an)
bias = an.tentative_parallax_bias.fillna(-0.02)
an['plx_corr'] = an.plx - bias
# The sweep computed the photocentre ratio with the uncorrected parallax. Distance must use the
# zero-point corrected parallax (matters a lot beyond ~1 kpc), so rescale the ratio here.
_k = (an.plx / an.plx_corr).where((an.plx > 0) & (an.plx_corr > 0))
for _c in ('ratio', 'ratio_p16', 'ratio_p84'):
    an[_c + '_raw'] = an[_c]
    an[_c] = an[_c] * _k
an = photometry(an, an.plx_corr.where(an.plx_corr / an.plx_err > 3, an.parallax - bias))
an['f_spec'] = 1.0361e-7 * (1 - an.eccentricity**2) ** 1.5 * an.K1**3 * an.period


def m2_from_spec(fs, m1, sini):
    """Solve (m2 sin i)^3 / (m1 + m2)^2 = f_spec."""
    if not (np.isfinite(fs) and np.isfinite(sini) and sini > 0 and fs > 0):
        return np.nan
    return dark_companion_mass(fs / sini**3, m1)


an['m2_min'] = [m2_from_spec(f, m, 1.0) for f, m in zip(an.f_spec, an.m1)]
an['m2'] = [m2_from_spec(f, m, s) for f, m, s in zip(an.f_spec, an.m1, an.sini_p50)]
an['m2_lo'] = [m2_from_spec(f, m, s) for f, m, s in zip(an.f_spec, an.m1, an.sini_p84)]  # larger sin i -> smaller mass
an['alpha_pred_min'] = an.a1sini_au * an.plx_corr  # smallest wobble [mas] if the companion is dark
# companion mass floor that holds for ANY primary mass (m1 -> 0): f_spec / sin^3 i
an['m2_floor'] = an.f_spec / an.sini_p84**3
an['m2_floor_best'] = an.f_spec / an.sini_p50**3
# argument of periastron must agree between astrometry and spectroscopy modulo 180 deg
an['domega'] = np.abs(((an.omega_astro - an.omega_spec + 90) % 180) - 90)
an['detected'] = (an.ti_stat > 35) & (an.dchi2 > 30)
an['plx_snr'] = an.plx_corr / an.plx_err


def mg_ms(m):
    """Absolute G magnitude of a main-sequence star of mass m (approximate)."""
    return np.interp(m, _MS[::-1], _MG[::-1])


# Light limit on the companion from the photocentre: ratio = 1 - beta (1+q)/q, beta = L2/(L1+L2).
q = (an.m2_lo / an.m1).clip(lower=0.05)
an['beta_max'] = ((1 - an.ratio_p16.clip(upper=1.0)) * q / (1 + q)).clip(lower=0.01, upper=0.99)
an['comp_absg_limit'] = an.abs_g0 - 2.5 * np.log10(an.beta_max / (1 - an.beta_max))   # companion must be fainter than this
an['absg_if_ms'] = mg_ms(an.m2_lo.clip(upper=5.0))                    # one main-sequence star of that mass
an['absg_if_pair'] = mg_ms((an.m2_lo / 2).clip(upper=5.0)) - 0.753     # two equal main-sequence stars
an['excl_single_ms'] = an.absg_if_ms < an.comp_absg_limit - 0.5
an['excl_pair'] = an.absg_if_pair < an.comp_absg_limit - 0.5
print('\n=== ANCHORED LANE ===')
print('rows', len(an), an.solution_type.value_counts().to_dict())
sb = an[an.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])]
det = sb[sb.detected]
print('SB1-type rows', len(sb), '| astrometric wobble detected at the spectroscopic period:', len(det))
print('ratio (a0 sin i)/(plx a1 sin i) for detections: quantiles', det.ratio.quantile([.05, .25, .5, .75, .95]).round(2).tolist())
good = det[(det.frac_multipeak < 0.05) & (det.plx_snr > 4) & (det.spec_significance > 8) & ((det.domega < 30) | (det.eccentricity < 0.1))]
print('clean detections (parallax S/N > 4, spectroscopic significance > 8, periastron angles agree):', len(good))
dark = good[(good.ratio_p16 < 1.3) & (good.ratio_p84 > 0.75)]
print('photocentre follows the visible star (ratio ~ 1):', len(dark))
for lo, name in ((3.0, 'BLACK-HOLE RANGE (mass floor > 3 Msun for any primary mass)'), (1.4, 'NEUTRON-STAR RANGE (mass floor 1.4-3)')):
    hi = 1e9 if lo == 3.0 else 3.0
    c2 = dark[(dark.m2_floor > lo) & (dark.m2_floor <= hi)].sort_values('m2_floor', ascending=False)
    print(f'\n{name}: {len(c2)} | not in any known list: {int((c2.known_cats == "").sum())} | luminous single star excluded: {int(c2.excl_single_ms.sum())} | pair excluded: {int(c2.excl_pair.sum())}')
    cols2 = ['source_id', 'g_mag', 'period', 'eccentricity', 'K1', 'spec_significance', 'f_spec', 'a0', 'ti_stat', 'inc', 'inc_p16', 'inc_p84', 'domega',
             'ratio', 'ratio_p16', 'ratio_p84', 'plx_corr', 'plx_snr', 'abs_g0', 'bp_rp0', 'm1', 'm2_floor', 'm2_lo', 'm2', 'beta_max', 'excl_single_ms', 'excl_pair', 'ruwe', 'known_cats']
    print(c2[cols2].round(3).head(40).to_string(index=False))
sel = dark[dark.m2_floor > 1.4].sort_values('m2_floor', ascending=False)
sel.to_csv(f'{D}/candidates_anchored.csv', index=False)
an.to_parquet(f'{D}/anchored_all.parquet')
