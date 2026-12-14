"""Build the compact model grids used by sedfit.py from the MIST v1.2 downloads.

1. Bolometric-correction grid: MIST BC tables (ATLAS12/SYNTHE spectra, Choi et al. 2016;
   extinction applied to the spectrum with the Cardelli, Clayton & Mathis 1989 law, R_V = 3.1)
   at [Fe/H] = 0, for the filters sedfit uses. Axes Teff (2500..60000 K), logg, A_V (0..6).
2. Main-sequence relation: from the MIST v1.2 (v/vcrit = 0.4) basic isochrones at [Fe/H] = 0,
   log L, log Teff and log g against initial mass at the ZAMS (EEP 202), the intermediate-age
   main sequence (IAMS, EEP 353, central X = 0.3, used as "mid main sequence") and the TAMS (EEP 454).

Usage: python sed_grid.py <mist_dir> <out.npz>
  <mist_dir> holds UBVRIplus/ PanSTARRS/ WISE/ GALEX/ SDSSugriz/ IPHAS/ (BC tables) and the
  extracted MIST_v1.2_vvcrit0.4_basic_isos/ folder.
"""
import os, sys, glob
import numpy as np

FILTERS = ['Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3', 'Bessell_U', 'Bessell_B', 'Bessell_V',
           '2MASS_J', '2MASS_H', '2MASS_Ks', 'PS_g', 'PS_r', 'PS_i', 'PS_z', 'PS_y',
           'WISE_W1', 'WISE_W2', 'WISE_W3', 'WISE_W4', 'GALEX_NUV', 'GALEX_FUV',
           'SDSS_u', 'SDSS_g', 'SDSS_r', 'SDSS_i', 'SDSS_z', 'INT_IPHAS_gR', 'INT_IPHAS_Ha', 'INT_IPHAS_gI']
SYSTEMS = ['UBVRIplus', 'PanSTARRS', 'WISE', 'GALEX', 'SDSSugriz', 'IPHAS']
TEFF_MAX = 60000.
AV_EXT = 8.0
AV_MIST_MAX = 6.0


def read_bc(path):
    with open(path) as f:
        lines = f.readlines()
    hdr = lines[5].lstrip('#').split()
    data = np.loadtxt(lines[6:])
    return hdr, data


def build_bc(mist_dir):
    cols = {}
    axes = None
    for sysname in SYSTEMS:
        hdr, d = read_bc(os.path.join(mist_dir, sysname, f'fehp000.{sysname}'))
        keep = d[:, 0] <= TEFF_MAX
        d = d[keep]
        teff, logg, av = (np.unique(d[:, i]) for i in (0, 1, 3))
        if axes is None:
            axes = (teff, logg, av)
        else:
            assert all(np.allclose(a, b) for a, b in zip(axes, (teff, logg, av)))
        it = np.searchsorted(teff, d[:, 0]); ig = np.searchsorted(logg, d[:, 1]); ia = np.searchsorted(av, d[:, 3])
        for j, name in enumerate(hdr):
            if name in FILTERS:
                cube = np.full((len(teff), len(logg), len(av)), np.nan)
                cube[it, ig, ia] = d[:, j]
                cols[name] = cube
    missing = [f for f in FILTERS if f not in cols]
    assert not missing, missing
    bc = np.stack([cols[f] for f in FILTERS], axis=-1)
    assert np.isfinite(bc).all(), 'grid has holes'
    # The MIST A_V axis is coarse above 1 mag (..., 1, 2, 4, 6) and the extinction of a broad band
    # is not linear in A_V. Resample it to 0.1 mag with a cubic spline along A_V (leave-one-out
    # check: cubic error < 0.001 mag at A_V = 1 and 2, linear error up to 0.03-0.11 mag).
    from scipy.interpolate import CubicSpline
    av_new = np.round(np.arange(0, axes[2].max() + 1e-9, 0.1), 2)
    cs = CubicSpline(axes[2], bc, axis=2)
    bc = cs(av_new)
    # Highly reddened targets push A_V past the MIST maximum (6). Extend to A_V = 8 linearly with
    # the slope dBC/dA_V at A_V = 6 (no curvature; sedfit flags fits that use A_V > 6).
    av_ext = np.round(np.arange(av_new[-1] + 0.1, AV_EXT + 1e-9, 0.1), 2)
    slope = cs(axes[2].max(), 1)
    bc = np.concatenate([bc, bc[:, :, -1:, :] + (av_ext - av_new[-1])[None, None, :, None] * slope[:, :, None, :]], axis=2)
    av_new = np.concatenate([av_new, av_ext])
    axes = (axes[0], axes[1], av_new)
    return axes, bc


def build_ms(mist_dir):
    fn = glob.glob(os.path.join(mist_dir, '**', 'MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.4_basic.iso'), recursive=True)[0]
    rows = []
    with open(fn) as f:
        for line in f:
            if line.startswith('#'):
                if 'EEP' in line and 'initial_mass' in line:
                    names = line.lstrip('#').split()
                continue
            if line.strip():
                rows.append(line.split())
    d = np.array(rows, float)
    c = {n: d[:, i] for i, n in enumerate(names)}
    out = {}
    mgrid = np.round(np.arange(0.5, 20.01, 0.05), 3)
    for tag, eep in (('zams', 202), ('iams', 353), ('tams', 454)):
        s = c['EEP'] == eep
        m = c['initial_mass'][s]
        o = np.argsort(m)
        m = m[o]
        _, u = np.unique(m, return_index=True)
        m = m[u]
        for q in ('log_L', 'log_Teff', 'log_g'):
            y = c[q][s][o][u]
            v = np.interp(np.log10(mgrid), np.log10(m), y, left=np.nan, right=np.nan)
            # the youngest MIST isochrone (10^5 yr) has no ZAMS point above ~12.5 Msun: extrapolate
            # linearly in log M from the 6 Msun..max range (flagged in the report)
            hi = mgrid > m.max()
            if hi.any():
                sel = m > 6.0
                cf = np.polyfit(np.log10(m[sel]), y[sel], 1)
                v[hi] = np.polyval(cf, np.log10(mgrid[hi]))
            out[f'ms_{tag}_{q}'] = v
        out[f'ms_{tag}_mrange'] = np.array([m.min(), m.max()])
    out['ms_mass'] = mgrid
    return out


if __name__ == '__main__':
    mist_dir, out = sys.argv[1], sys.argv[2]
    (teff, logg, av), bc = build_bc(mist_dir)
    ms = build_ms(mist_dir)
    np.savez_compressed(out, av_mist_max=AV_MIST_MAX, teff=teff, logg=logg, av=av, bc=bc, filters=np.array(FILTERS), **ms)
    print('BC grid', bc.shape, 'Teff', teff.min(), teff.max(), 'logg', logg.min(), logg.max(), 'Av', av)
    for tag in ('zams', 'iams', 'tams'):
        for m in (1, 2, 4, 8, 15):
            i = np.argmin(abs(ms['ms_mass'] - m))
            print(tag, m, 'logL %.2f Teff %.0f logg %.2f' % (ms[f'ms_{tag}_log_L'][i], 10 ** ms[f'ms_{tag}_log_Teff'][i], ms[f'ms_{tag}_log_g'][i]))
