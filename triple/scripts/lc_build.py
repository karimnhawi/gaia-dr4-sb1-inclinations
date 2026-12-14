#!/usr/bin/env python
"""Build light curves of TIC 209218292 for eclipse modelling and timing, and run per-pixel difference-image tests.

Light curves (all times BTJD = BJD_TDB - 2457000):
  spoc67   : SPOC 120-s PDCSAP, sector 67 (crowding-corrected by SPOC)
  qlp67/92/94 : QLP 200-s (SAP_FLUX: KSPSAP is detrended with a filter that can eat 1-h eclipses)
  cut27/67/92/94 : own aperture photometry on TESScut FFI cutouts (600 s in S27, 200 s later)
Each is normalised and detrended with an eclipse-masked running median (0.75 d), then saved to lcs.npz.

Difference images: for every eclipse (both primary and secondary), in-eclipse mean (|dt| < 0.35 h) minus the
mean of the flanks (0.9 h < |dt| < 2.0 h), per pixel, averaged over events; the same at quadrature gives the noise.
A Gaussian PSF (width from the direct image) is fitted to the difference image; offsets from the target and
from Gaia DR3 neighbours are reported. Bootstrap over events gives the centroid error.

Usage: uv run --with lightkurve,matplotlib python lc_build.py DATADIR OUTDIR GAIA_NEIGH_TSV
"""
import os, sys, glob, json, warnings
import numpy as np
import lightkurve as lk
from astropy.io import fits
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
DATA, OUT, NEIGH = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
RA0, DEC0 = 299.30501559446, -28.96031644773   # TIC 8.2 (J2000 at epoch 2000)
# ephemeris of the half-period SPOC TCE -> full inner period
P_IN = float(os.environ.get('P_IN', 2 * 0.4534568924025461))      # default: SPOC S67 TCE; final runs use the 3-sector ephemeris
T_EPOCH = float(os.environ.get('T_EPOCH', 3127.0072595490383))
HALF_W = 0.35 / 24   # in-eclipse half window (d)
FL1, FL2 = 0.9 / 24, 2.0 / 24


def neighbours():
    rows = []
    for line in open(NEIGH):
        p = line.rstrip('\n').split('\t')
        try:
            rows.append((int(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[0])))
        except Exception:
            pass
    return rows


NB = neighbours()


def ecl_phase(t):
    """distance (d) to the nearest eclipse of either kind (half-period grid)"""
    ph = ((t - T_EPOCH) / (P_IN / 2)) % 1
    ph[ph > 0.5] -= 1
    return ph * P_IN / 2


def detrend(t, f, win=0.75, mask_half=1.6 / 24):
    """running median with eclipses masked, evaluated per contiguous segment"""
    o = np.argsort(t)
    t, f = t[o], f[o]
    m_ok = np.abs(ecl_phase(t)) > mask_half
    to, fo = t[m_ok], f[m_ok]
    lo = np.searchsorted(to, t - win / 2)
    hi = np.searchsorted(to, t + win / 2)
    trend = np.array([np.median(fo[a:b]) if b - a > 10 else np.nan for a, b in zip(lo, hi)])
    out = np.empty_like(f)
    out[o] = f / trend
    return out


def clean(t, f, e, q=None):
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0)
    if q is not None:
        m &= (q == 0)
    t, f, e = t[m], f[m], e[m]
    med = np.nanmedian(f)
    return t, f / med, e / med


def sigclip(t, f, e, nsig=4.5):
    r = f - 1
    mad = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
    m = np.isfinite(f) & (r < nsig * mad) & (r > -12 * mad)
    return t[m], f[m], e[m]


LCS = {}

# ---- SPOC 2-min, sector 67
f = glob.glob(f'{DATA}/mastDownload/TESS/*s0067*/*_lc.fits')[0]
lc = lk.read(f, quality_bitmask='default')
t, fl, er = clean(lc.time.value, lc.pdcsap_flux.value, lc.pdcsap_flux_err.value)
fd = detrend(t, fl)
t, fd, er = sigclip(t, fd, er)
LCS['spoc67'] = (t, fd, er, 120.0)
hdr = fits.getheader(f, 1)
print('spoc67', len(t), 'CROWDSAP', hdr.get('CROWDSAP'), 'FLFRCSAP', hdr.get('FLFRCSAP'), 'rms ppt', np.std(fd - 1) * 1e3, flush=True)

# ---- QLP (SAP_FLUX, quality 0)
for f in sorted(glob.glob(f'{DATA}/mastDownload/HLSP/hlsp_qlp*/*.fits')):
    s = int(f.split('_s00')[1][:2]) if '_s00' in f else int(f.split('_s0')[1][:3])
    d = fits.getdata(f, 1)
    t, fl, er = clean(d['TIME'], d['SAP_FLUX'], np.full(len(d), np.nan) if 'SAP_FLUX_ERR' not in d.names else d['SAP_FLUX_ERR'], d['QUALITY'])
    if not np.isfinite(er).any() or len(er) == 0:
        t, fl, _ = clean(d['TIME'], d['SAP_FLUX'], np.ones(len(d)), d['QUALITY'])
        er = np.full(len(t), 1.4826 * np.median(np.abs(np.diff(fl))) / np.sqrt(2))
    fd = detrend(t, fl)
    t, fd, er = sigclip(t, fd, er)
    LCS[f'qlp{s}'] = (t, fd, er, 200.0)
    print(f'qlp{s}', len(t), 'rms ppt', np.std(fd - 1) * 1e3, flush=True)

# ---- TESScut own photometry + difference images
diff_res = {}


def gauss2d(p, X, Y):
    a, x0, y0, s, b = p
    return a * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * s ** 2)) + b


def fit_psf(img, X, Y, x0, y0, s0=None, w=None):
    if w is None:
        w = np.ones_like(img)
    p0 = [img.max() if img.max() > 0 else 1.0, x0, y0, s0 or 0.8, 0.0]
    fix_s = s0 is not None

    def res(p):
        pp = list(p)
        if fix_s:
            pp = [p[0], p[1], p[2], s0, p[3]]
        return ((gauss2d(pp, X, Y) - img) * w).ravel()
    q0 = [p0[0], p0[1], p0[2], p0[4]] if fix_s else p0
    r = least_squares(res, q0)
    if fix_s:
        return np.array([r.x[0], r.x[1], r.x[2], s0, r.x[3]])
    return r.x


def event_diff(t, cube, centers):
    """per-event difference image (in-eclipse minus flanks), returns array (n_event, ny, nx)"""
    out = []
    for tc in centers:
        dt = t - tc
        ins = np.abs(dt) < HALF_W
        fl = (np.abs(dt) > FL1) & (np.abs(dt) < FL2)
        if ins.sum() >= 2 and fl.sum() >= 4:
            out.append(np.nanmean(cube[ins], 0) - np.nanmean(cube[fl], 0))
    return np.array(out)


def pixel_analysis(name, t, cube, wcs, tc_min, tc_max):
    ny, nx = cube.shape[1:]
    Y, X = np.mgrid[0:ny, 0:nx]
    xt, yt = [float(v) for v in wcs.all_world2pix(RA0, DEC0, 0)]
    direct = np.nanmedian(cube, 0)
    n0 = np.floor((tc_min - T_EPOCH) / (P_IN / 2)) - 1
    n1 = np.ceil((tc_max - T_EPOCH) / (P_IN / 2)) + 1
    cen = T_EPOCH + np.arange(n0, n1 + 1) * P_IN / 2
    quad = cen + P_IN / 4
    D = event_diff(t, cube, cen)
    Q = event_diff(t, cube, quad)
    if len(D) < 5:
        return None
    dimg = -np.nanmean(D, 0)                # positive = flux lost in eclipse
    qimg = -np.nanmean(Q, 0)
    noise = np.nanstd(Q, 0) / np.sqrt(len(D))
    # PSF width from the direct image near the target
    box = (np.abs(X - xt) <= 3) & (np.abs(Y - yt) <= 3)
    pd_ = fit_psf(np.where(box, direct, 0), X, Y, xt, yt)
    s0 = abs(pd_[3])
    w = np.where(box, 1 / np.maximum(noise, 1e-9), 0)
    pdiff = fit_psf(dimg, X, Y, xt, yt, s0=s0, w=w)
    # bootstrap over events
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(200):
        k = rng.integers(0, len(D), len(D))
        bimg = -np.nanmean(D[k], 0)
        bs.append(fit_psf(bimg, X, Y, xt, yt, s0=s0, w=w)[1:3])
    bs = np.array(bs)
    dx, dy = pdiff[1] - pd_[1], pdiff[2] - pd_[2]
    sx, sy = np.std(bs[:, 0]), np.std(bs[:, 1])
    pix = 21.0
    # the same for quadrature (should give no signal)
    snr_peak = float((dimg / noise)[int(round(yt)), int(round(xt))])
    # neighbour offsets in pixels
    nbp = []
    for sid, ra, dec, g, r in NB[:40]:
        x, y = wcs.all_world2pix(ra, dec, 0)
        nbp.append((sid, g, r, float(x), float(y)))
    # offset in arcsec of diff-image centroid from direct-image centroid (target)
    off = float(np.hypot(dx, dy) * pix)
    off_err = float(np.hypot(sx, sy) * pix)
    # chi2 test: is the difference image consistent with a PSF at the target position vs at each neighbour?
    def chi2_at(x0, y0):
        r = least_squares(lambda p: ((gauss2d([p[0], x0, y0, s0, p[1]], X, Y) - dimg) * w).ravel(), [dimg.max(), 0])
        return float(np.sum(r.fun ** 2)), float(r.x[0])
    c_t, a_t = chi2_at(pd_[1], pd_[2])
    alt = []
    for sid, g, r, x, y in nbp[1:12]:
        if -2 < x < nx + 1 and -2 < y < ny + 1:
            c, a = chi2_at(x, y)
            alt.append(dict(source_id=sid, G=g, sep=r, dchi2=round(c - c_t, 1)))
    res = dict(n_events=int(len(D)), psf_sigma_pix=round(float(s0), 3), direct_xy=[round(float(pd_[1]), 3), round(float(pd_[2]), 3)],
               wcs_target_xy=[round(float(xt), 3), round(float(yt), 3)],
               diff_xy=[round(float(pdiff[1]), 3), round(float(pdiff[2]), 3)], offset_arcsec=round(off, 2), offset_err_arcsec=round(off_err, 2),
               offset_sigma=round(off / max(off_err, 1e-9), 2), diff_peak_snr=round(snr_peak, 1),
               depth_frac_from_diff=round(float(pdiff[0] / pd_[0]), 5), quad_peak_snr=round(float((qimg / noise)[int(round(yt)), int(round(xt))]), 2),
               chi2_target=round(c_t, 1), neighbours_dchi2=alt)
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for a, img, ttl in zip(ax, [direct, dimg / noise, qimg / noise], ['direct (median)', 'eclipse difference / noise', 'quadrature difference / noise']):
        im = a.imshow(img, origin='lower', cmap='viridis')
        plt.colorbar(im, ax=a, fraction=0.046)
        a.plot(xt, yt, 'r+', ms=14, mew=2)
        for sid, g, r, x, y in nbp[1:]:
            if -1 < x < nx and -1 < y < ny:
                a.plot(x, y, 'wo', ms=max(2, 14 - g * 0.6), mfc='none')
                if g < 18:
                    a.text(x + 0.3, y + 0.3, f'{g:.1f}', color='w', fontsize=7)
        a.set_title(f'{name}: {ttl}', fontsize=9)
    ax[1].plot(pdiff[1], pdiff[2], 'mx', ms=10, mew=2)
    fig.tight_layout()
    fig.savefig(f'{OUT}/diffimg_{name}.png', dpi=110)
    plt.close(fig)
    return res


def own_phot(f, name):
    tpf = lk.read(f, quality_bitmask='default') if not f.endswith('astrocut.fits') else lk.TessTargetPixelFile(f, quality_bitmask='default')
    t = tpf.time.value
    cube = np.array(tpf.flux.value, float)
    ok = np.isfinite(t) & np.all(np.isfinite(cube.reshape(len(t), -1)), 1) & (np.nansum(cube.reshape(len(t), -1), 1) > 0)
    t, cube = t[ok], cube[ok]
    ny, nx = cube.shape[1:]
    Y, X = np.mgrid[0:ny, 0:nx]
    xt, yt = [float(v) for v in tpf.wcs.all_world2pix(RA0, DEC0, 0)]
    rr = np.hypot(X - xt, Y - yt)
    is_cut = 'astrocut' in f
    if is_cut:
        # background: median of the faintest 40% of pixels more than 5 px from the target, per cadence
        bmask = rr > 5
        flat = cube[:, bmask]
        thr = np.nanpercentile(np.nanmedian(flat, 0), 40)
        bsel = np.nanmedian(flat, 0) < thr
        bkg = np.nanmedian(flat[:, bsel], 1)
        cube = cube - bkg[:, None, None]
    else:
        bkg = np.zeros(len(t))
    best = None
    for rad in (1.0, 1.5, 2.0, 2.5):
        ap = rr <= rad
        fl = cube[:, ap].sum(1)
        tt, ff, ee = clean(t, fl, np.sqrt(np.abs(fl)) + 1)
        fd = detrend(tt, ff)
        tt, fd, ee = sigclip(tt, fd, ee)
        cdpp = 1.4826 * np.median(np.abs(np.diff(fd))) / np.sqrt(2)
        if best is None or cdpp < best[0]:
            best = (cdpp, rad, tt, fd)
    cdpp, rad, tt, fd = best
    # drop cadences with high scattered light (background > 3 x median) for FFIs
    if is_cut:
        bk = np.interp(tt, t, bkg)
        m = bk < np.nanmedian(bkg) + 5 * 1.4826 * np.nanmedian(np.abs(bkg - np.nanmedian(bkg)))
        tt, fd = tt[m], fd[m]
    ee = np.full(len(tt), 1.4826 * np.median(np.abs(np.diff(fd))) / np.sqrt(2))
    print(name, 'aperture radius', rad, 'px; n', len(tt), 'point rms ppt', round(cdpp * 1e3, 3), flush=True)
    # crowding: Gaia flux of neighbours inside the aperture (G band)
    fn = 0.0
    for sid, ra, dec, g, r in NB[1:]:
        x, y = tpf.wcs.all_world2pix(ra, dec, 0)
        if np.hypot(x - xt, y - yt) <= rad + 0.5:
            fn += 10 ** (-0.4 * (g - NB[0][3]))
    exp = float(np.median(np.diff(tt))) * 86400
    pa = pixel_analysis(name, t, cube, tpf.wcs, t.min(), t.max())
    if pa:
        pa['aperture_radius_px'] = rad
        pa['neighbour_flux_in_aperture_G'] = round(fn, 4)
        diff_res[name] = pa
        print(name, json.dumps(pa), flush=True)
    return tt, fd, ee, exp


# SPOC TPF sector 67 (2-min) for the pixel analysis
f = glob.glob(f'{DATA}/mastDownload/TESS/*s0067*/*_tp.fits')[0]
own_phot(f, 'tpf67_2min')
for f in sorted(glob.glob(f'{DATA}/tesscut/*astrocut.fits')):
    s = int(f.split('tess-s00')[1][:2])
    tt, fd, ee, exp = own_phot(f, f'cut{s}')
    LCS[f'cut{s}'] = (tt, fd, ee, 600.0 if s == 27 else 200.0)

np.savez_compressed(f'{OUT}/lcs.npz', **{k + '_t': v[0] for k, v in LCS.items()}, **{k + '_f': v[1] for k, v in LCS.items()},
                    **{k + '_e': v[2] for k, v in LCS.items()}, **{k + '_exp': np.array(v[3]) for k, v in LCS.items()})
json.dump(diff_res, open(f'{OUT}/diffimg.json', 'w'), indent=1)

# quick folded plots for every light curve
fig, axs = plt.subplots(2, 4, figsize=(16, 7))
for a, (k, (t, fd, e, exp)) in zip(axs.ravel(), LCS.items()):
    ph = ((t - T_EPOCH) / P_IN + 0.25) % 1 - 0.25
    a.plot(ph, (fd - 1) * 1e3, ',', color='0.6')
    bins = np.linspace(-0.25, 0.75, 201)
    idx = np.digitize(ph, bins)
    mb = [np.nanmean(fd[idx == i]) for i in range(1, len(bins))]
    a.plot(0.5 * (bins[1:] + bins[:-1]), (np.array(mb) - 1) * 1e3, 'k.-', ms=3)
    a.set_ylim(-4, 2.5)
    a.set_title(f'{k}  rms {np.std(fd - 1) * 1e3:.2f} ppt', fontsize=9)
fig.tight_layout()
fig.savefig(f'{OUT}/fold_all.png', dpi=100)
print('done')
