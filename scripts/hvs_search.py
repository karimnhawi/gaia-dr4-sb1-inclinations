"""Fast-star search over every Gaia DR4 source with a radial velocity (gaia_source rows with RV).

Stage 1 (per file, vectorised): Galactic rest-frame speed at the nominal distance 1/(parallax - bias),
and the distance-free line-of-sight speed in the Galactic rest frame. Rows that could be fast are kept.
Stage 2 (kept rows): Monte Carlo over parallax, proper motion (with correlations) and RV; speed
percentiles and the probability of exceeding the McMillan17 escape speed at the star's position.
Usage: hvs_search.py DATA vesc_grid.npz OUT.parquet [workers]
"""
import glob, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings('ignore')
D, GRID, OUT = sys.argv[1:4]
NW = int(sys.argv[4]) if len(sys.argv) > 4 else 8
COLS = ['source_id', 'ra', 'dec', 'l', 'b', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error',
        'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr', 'tentative_parallax_bias', 'ruwe', 'astrometric_params',
        'astrometric_excess_noise', 'ipd_frac_multi_peak', 'ipd_gof_harmonic_amplitude', 'visibility_periods_used', 'unreliable_astrometry',
        'phot_g_mean_mag', 'bp_rp', 'phot_bp_rp_excess_factor' if False else 'phot_proc_flag', 'radial_velocity', 'radial_velocity_error',
        'radial_velocity_origin', 'rv_nb_transits', 'rv_expected_sig_to_noise', 'rv_renormalised_gof', 'rv_single_outlier_probability',
        'has_systemic_rv', 'rv_assumed_sb2', 'fraction_double_lined', 'fraction_emission_lines', 'grvs_mag', 'rvs_spec_sig_to_noise',
        'vbroad', 'teff', 'logg', 'mh', 'ag', 'ebpminrp', 'distance_gspphot', 'phot_variable_flag', 'phot_variable_best_class']
A_G = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
                [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669]])
K = 4.740470446; R0 = 8.122; ZSUN = 0.0208; VSUN = np.array([12.9, 245.6, 7.78])
g = np.load(GRID)
_vesc = RegularGridInterpolator((np.log(g['R']), np.log(g['Z'] + 0.01)), g['vesc'], bounds_error=False, fill_value=None)


def vesc(R, z):
    return _vesc(np.column_stack([np.log(np.clip(R, 0.1, 150)), np.log(np.clip(np.abs(z), 0, 150) + 0.01)]))


def unit_vectors(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    ca, sa, cd, sd = np.cos(a), np.sin(a), np.cos(d), np.sin(d)
    r = np.stack([cd * ca, cd * sa, sd]); p = np.stack([-sa, ca, 0 * sa]); q = np.stack([-sd * ca, -sd * sa, cd])
    return A_G @ r, A_G @ p, A_G @ q


def kinematics(rhat, phat, qhat, dist, pmra, pmdec, rv):
    """Galactocentric position (kpc) and Galactic rest-frame velocity (km/s); arrays broadcast."""
    pos = dist * rhat
    vel = K * dist * (pmra * phat + pmdec * qhat) + rv * rhat + VSUN[:, None]
    gc = np.stack([pos[0] - R0, pos[1], pos[2] + ZSUN])
    return gc, vel


def stage1(f):
    t = pq.read_table(f, columns=COLS).to_pandas()
    t = t[np.isfinite(t.radial_velocity) & np.isfinite(t.parallax) & np.isfinite(t.pmra)]
    if t.empty:
        return None
    rh, ph, qh = unit_vectors(t.ra.values, t.dec.values)
    bias = t.tentative_parallax_bias.fillna(-0.02).values
    plx = t.parallax.values - bias
    d = np.where(plx > 0, 1 / np.clip(plx, 1e-3, None), np.nan)
    gc, v = kinematics(rh, ph, qh, d, t.pmra.values, t.pmdec.values, t.radial_velocity.values)
    t['v_nom'] = np.sqrt((v**2).sum(0))
    t['vlos_grf'] = t.radial_velocity.values + (VSUN[:, None] * rh).sum(0)  # distance-free
    t['r_gc_nom'] = np.sqrt((gc**2).sum(0))
    t['vesc_nom'] = vesc(np.hypot(gc[0], gc[1]), gc[2])
    keep = (t.v_nom > 400) | (np.abs(t.vlos_grf) > 350)
    return t[keep].copy()


def stage2(t, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _, s in t.iterrows():
        sig = np.array([s.parallax_error, s.pmra_error, s.pmdec_error])
        C = np.array([[1, s.parallax_pmra_corr, s.parallax_pmdec_corr], [s.parallax_pmra_corr, 1, s.pmra_pmdec_corr],
                      [s.parallax_pmdec_corr, s.pmra_pmdec_corr, 1]])
        C = np.nan_to_num(C) * np.outer(sig, sig)
        x = rng.multivariate_normal([s.parallax - (s.tentative_parallax_bias if np.isfinite(s.tentative_parallax_bias) else -0.02), s.pmra, s.pmdec], C, n, method='cholesky' if np.all(np.linalg.eigvalsh(C) > 0) else 'svd')
        rv = s.radial_velocity + rng.normal(0, max(s.radial_velocity_error, 0.1) if np.isfinite(s.radial_velocity_error) else 5, n)
        ok = x[:, 0] > 0
        rh, ph, qh = unit_vectors(np.array([s.ra]), np.array([s.dec]))
        d = 1 / np.where(ok, x[:, 0], np.nan)
        gc, v = kinematics(rh, ph, qh, d[None, :], x[:, 1][None, :], x[:, 2][None, :], rv[None, :])
        sp = np.sqrt((v**2).sum(0)); R = np.hypot(gc[0], gc[1]); ve = vesc(R, gc[2])
        rr = np.sqrt((gc**2).sum(0)); vr = (gc * v).sum(0) / rr
        okk = ok & np.isfinite(sp)
        q = lambda a, p: float(np.nanpercentile(a[okk], p)) if okk.any() else np.nan
        out.append(dict(source_id=s.source_id, frac_plx_pos=ok.mean(), v_p16=q(sp, 16), v_p50=q(sp, 50), v_p84=q(sp, 84),
                        vesc_p50=q(ve, 50), p_unbound=float(np.mean(okk & (sp > ve))), p_unbound_497=float(np.mean(okk & (sp > 497 * (ve / 599.7)))),
                        r_gc_p50=q(rr, 50), vr_gc_p50=q(vr, 50), cos_radial=float(np.nanmedian((vr / sp)[okk])) if okk.any() else np.nan,
                        dist_p50=q(d, 50)))
    return pd.DataFrame(out)


if __name__ == '__main__':
    files = sorted(glob.glob(f'{D}/GaiaSourceWithRv/data/**/*.parquet', recursive=True))
    print(len(files), 'files', flush=True)
    parts = []
    with Pool(NW) as pool:
        for i, r in enumerate(pool.imap_unordered(stage1, files, chunksize=4)):
            if r is not None and len(r):
                parts.append(r)
            if i % 200 == 0:
                print(i, sum(len(p) for p in parts), flush=True)
    pre = pd.concat(parts, ignore_index=True)
    print('stage 1 kept', len(pre), flush=True)
    pre.to_parquet(OUT.replace('.parquet', '_stage1.parquet'))
    k = max(NW * 4, 1)
    chunks = [pre.iloc[i::k] for i in range(k)]
    with Pool(NW) as pool:
        mc = pd.concat(pool.map(stage2, chunks), ignore_index=True)
    res = pre.merge(mc, on='source_id')
    res.to_parquet(OUT)
    print('done', len(res), '| p_unbound>0.5:', int((res.p_unbound > 0.5).sum()), flush=True)
