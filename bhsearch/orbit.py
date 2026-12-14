"""Astrometric (and joint astrometric + radial-velocity) orbit fitting on Gaia DR4 epoch data.

Conventions (Gaia DR4 documentation, table epoch_astrometry):
  w        along-scan local plane coordinate of the image centroid [mas]
  theta    scan position angle; dw/d(alpha*) = sin(theta), dw/d(delta) = cos(theta)
  f        along-scan parallax factor
  t        barycentric observation time [days since J2017.5]
Photocentre orbit in Thiele-Innes form:
  d(delta)  = A X + F Y,   d(alpha*) = B X + G Y,
  X = cos E - e,  Y = sqrt(1 - e^2) sin E.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

YEAR = 365.25
J2010_TO_REF_DAYS = 7.5 * YEAR  # epoch data are counted from J2010.0; DR4 reference epoch is J2017.5
AU_KMS_DAY = 1.495978707e8 / 86400.0  # 1 AU/day in km/s
K_CONST = 2 * np.pi * AU_KMS_DAY  # K[km/s] = K_CONST * a1 sin i [AU] / (P[d] sqrt(1-e^2))


# --------------------------------------------------------------------------- data


@dataclass
class Epochs:
    """Per field-of-view transit astrometry of one source."""

    t: np.ndarray  # days since J2017.5 (barycentric)
    w: np.ndarray  # mas
    sig: np.ndarray  # mas
    theta: np.ndarray  # rad
    f: np.ndarray  # parallax factor (along scan)
    n_ccd: np.ndarray
    g_mag: float = np.nan
    n_transits_raw: int = 0

    def __len__(self):
        return len(self.t)


def bin_transits_arrays(obs_time_tcb, bary_corr, scan_pos_angle, parallax_factor_al, centroid_pos_al,
                        centroid_pos_error_al, used_by_agis_al, clip=4.0):
    """Vectorised collapse of the nine AF CCD measurements of each transit into one point.

    Inputs: arrays of shape (n_transit, 10) (index 0 = sky mapper, ignored) or (n_transit,).
    Times in ns since J2010.0. Returns dict of per-transit arrays plus a validity mask.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        t_ns = np.asarray(obs_time_tcb, dtype=float)[:, 1:]
        th = np.deg2rad(np.asarray(scan_pos_angle, dtype=float)[:, 1:])
        w = np.asarray(centroid_pos_al, dtype=float)[:, 1:]
        s = np.asarray(centroid_pos_error_al, dtype=float)[:, 1:]
        used = np.asarray(used_by_agis_al, dtype=float)[:, 1:] > 0.5
        ok = used & np.isfinite(w) & np.isfinite(s) & (s > 0) & np.isfinite(t_ns) & (np.abs(w) < 1e6)
        n0 = ok.sum(1)
        wn = np.where(ok, w, np.nan)
        med = np.nanmedian(np.where(n0[:, None] > 0, wn, 0.0), axis=1)
        mad = 1.4826 * np.nanmedian(np.where(n0[:, None] > 0, np.abs(wn - med[:, None]), 0.0), axis=1)
        smed = np.nanmedian(np.where(ok, s, np.nan) if ok.any() else s, axis=1)
        scale = np.fmax(mad, smed)
        keep = ok & (np.abs(w - med[:, None]) < clip * scale[:, None])
        use_clip = (n0 >= 4) & (keep.sum(1) >= 3)
        m = np.where(use_clip[:, None], keep, ok)
        n = m.sum(1)
        wt = np.where(m, 1.0 / s**2, 0.0)
        sw = wt.sum(1)
        wm = np.where(m, wt * w, 0.0).sum(1) / sw
        err = np.sqrt(1.0 / sw)
        scat = np.sqrt(np.where(m, wt * (w - wm[:, None]) ** 2, 0.0).sum(1) / sw / np.maximum(n - 1, 1))
        err = np.where(n >= 3, np.fmax(err, scat), err)
        bc = np.asarray(bary_corr, dtype=float)
        tm = np.where(m, t_ns, 0.0).sum(1) / np.maximum(n, 1)
        t = (tm + np.where(np.isfinite(bc), bc, 0.0)) / 1e9 / 86400.0 - J2010_TO_REF_DAYS
        theta = np.arctan2(np.where(m, np.sin(th), 0.0).sum(1), np.where(m, np.cos(th), 0.0).sum(1))
        pf = np.asarray(parallax_factor_al, dtype=float)
        valid = (n > 0) & np.isfinite(pf) & np.isfinite(wm) & np.isfinite(err) & (err > 0)
    return dict(t=t, w=wm, sig=err, theta=theta, f=pf, n_ccd=n), valid


def bin_transits(obs_time_tcb, bary_corr, scan_pos_angle, parallax_factor_al, centroid_pos_al,
                 centroid_pos_error_al, used_by_agis_al, g_mag=None, clip=4.0) -> Epochs:
    """Per-transit binning for one source (see bin_transits_arrays)."""
    d, valid = bin_transits_arrays(obs_time_tcb, bary_corr, scan_pos_angle, parallax_factor_al,
                                   centroid_pos_al, centroid_pos_error_al, used_by_agis_al, clip)
    o = np.flatnonzero(valid)
    o = o[np.argsort(d["t"][o])]
    g = float(np.nanmedian(g_mag)) if g_mag is not None and len(np.atleast_1d(g_mag)) else np.nan
    return Epochs(*(d[k][o] for k in ("t", "w", "sig", "theta", "f", "n_ccd")), g_mag=g,
                  n_transits_raw=len(valid))


# --------------------------------------------------------------------------- Kepler


def kepler_E(M, e):
    """Eccentric anomaly by safeguarded Newton iteration (vectorised).

    |E - M| = e|sin E| <= e, so [M - e, M + e] always brackets the root.
    A Newton step that leaves the current bracket is replaced by bisection,
    so this converges for every phase at any e < 1. (The previous plain
    Newton version failed for some phases from e ~ 0.91 upward.)
    """
    M = np.mod(np.asarray(M, dtype=float), 2 * np.pi)
    if e <= 0:
        return M.copy()
    lo, hi = M - e, M + e
    E = np.clip(M + e * np.sin(M) / (1 - np.sin(M + e) + np.sin(M)), lo, hi)
    for _ in range(100):
        f = E - e * np.sin(E) - M
        lo = np.where(f < 0, E, lo)
        hi = np.where(f > 0, E, hi)
        En = E - f / (1 - e * np.cos(E))
        En = np.where((En >= lo) & (En <= hi), En, 0.5 * (lo + hi))
        d = np.max(np.abs(En - E)) if En.size else 0.0
        E = En
        if d < 1e-12:
            break
    return E


def xy(t, P, e, T0):
    E = kepler_E(2 * np.pi * (t - T0) / P, e)
    return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E), E


def thiele_innes_to_campbell(A, B, F, G):
    """(a0 [same unit], inclination, omega, Omega) with angles in rad; Omega in [0, pi)."""
    k = 0.5 * (A * A + B * B + F * F + G * G)
    m = A * G - B * F
    j = np.sqrt(max(k * k - m * m, 0.0))
    a = np.sqrt(k + j)
    inc = np.arccos(np.clip(m / (a * a), -1, 1))
    wpO = np.arctan2(B - F, A + G)
    wmO = np.arctan2(-B - F, A - G)
    om, Om = 0.5 * (wpO + wmO), 0.5 * (wpO - wmO)
    if Om < 0:
        om, Om = om + np.pi, Om + np.pi
    if Om >= np.pi:
        om, Om = om - np.pi, Om - np.pi
    return a, inc, np.mod(om, 2 * np.pi), Om


def campbell_to_thiele_innes(a, inc, om, Om):
    co, so, cO, sO, ci = np.cos(om), np.sin(om), np.cos(Om), np.sin(Om), np.cos(inc)
    A = a * (co * cO - so * sO * ci)
    B = a * (co * sO + so * cO * ci)
    F = a * (-so * cO - co * sO * ci)
    G = a * (-so * sO + co * cO * ci)
    return A, B, F, G


# --------------------------------------------------------------------------- linear algebra


def _base_design(ep: Epochs):
    s, c = np.sin(ep.theta), np.cos(ep.theta)
    ty = ep.t / YEAR
    return np.column_stack([s, c, ep.f, ty * s, ty * c])


def _wls(D, y, sig):
    Dw = D / sig[:, None]
    yw = y / sig
    beta, *_ = np.linalg.lstsq(Dw, yw, rcond=None)
    r = yw - Dw @ beta
    return beta, float(r @ r), Dw


def fit_single(ep: Epochs):
    """Five-parameter single-star solution. Returns (params, chi2, cov)."""
    D = _base_design(ep)
    beta, chi2, Dw = _wls(D, ep.w, ep.sig)
    cov = np.linalg.inv(Dw.T @ Dw)
    return beta, chi2, cov


def _orbit_design(ep: Epochs, P, e, T0):
    X, Y, _ = xy(ep.t, P, e, T0)
    s, c = np.sin(ep.theta), np.cos(ep.theta)
    # columns multiply A, B, F, G
    return np.column_stack([X * c, X * s, Y * c, Y * s])


def circular_periodogram(ep: Epochs, periods, sig=None):
    """chi2 of a 9-parameter (5 + circular orbit) fit at each trial period."""
    sig = ep.sig if sig is None else sig
    base = _base_design(ep) / sig[:, None]
    yw = ep.w / sig
    s, c = np.sin(ep.theta) / sig, np.cos(ep.theta) / sig
    out = np.empty(len(periods))
    for i0 in range(0, len(periods), 512):
        Pc = np.asarray(periods[i0:i0 + 512])
        ph = 2 * np.pi * ep.t[None, :] / Pc[:, None]
        cp, sp = np.cos(ph), np.sin(ph)
        D = np.empty((len(Pc), len(ep), 9))
        D[:, :, :5] = base[None]
        D[:, :, 5] = cp * c
        D[:, :, 6] = cp * s
        D[:, :, 7] = sp * c
        D[:, :, 8] = sp * s
        N = np.einsum("pni,pnj->pij", D, D)
        b = np.einsum("pni,n->pi", D, yw)
        N += 1e-12 * np.eye(9)[None] * np.trace(N, axis1=1, axis2=2)[:, None, None]
        beta = np.linalg.solve(N, b[..., None])[..., 0]
        out[i0:i0 + 512] = yw @ yw - np.einsum("pi,pi->p", beta, b)
    return out


@dataclass
class OrbitFit:
    P: float
    e: float
    T0: float
    lin: np.ndarray  # dalpha, ddelta, parallax, pmra, pmdec, A, B, F, G
    chi2: float
    chi2_single: float
    n: int
    jitter: float
    a0: float
    inc: float
    omega: float
    Omega: float
    cov: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def parallax(self):
        return self.lin[2]

    @property
    def mass_function(self):
        """Astrometric mass function (a0/parallax)^3 / P[yr]^2 in solar masses."""
        return (self.a0 / self.parallax) ** 3 / (self.P / YEAR) ** 2

    @property
    def dof(self):
        return self.n - 12


def _solve_at(ep, base_w, yw, sig, P, e, T0):
    D = np.hstack([base_w, _orbit_design(ep, P, e, T0) / sig[:, None]])
    beta, *_ = np.linalg.lstsq(D, yw, rcond=None)
    r = yw - D @ beta
    return beta, r


def _pack(ep, sig, P, e, T0, chi2_single, jitter):
    base_w = _base_design(ep) / sig[:, None]
    beta, r = _solve_at(ep, base_w, ep.w / sig, sig, P, e, T0)
    a0, inc, om, Om = thiele_innes_to_campbell(*beta[5:9])
    return OrbitFit(P, e, np.mod(T0, P), beta, float(r @ r), chi2_single, len(ep), jitter, a0, inc, om, Om)


def refine(ep: Epochs, P0, sig=None, e_grid=(0.0, 0.45, 0.8), n_phase=4, p_window=0.08, fix=None):
    """Eccentric fit near trial period P0 by variable projection.

    fix: optional dict with any of P, e, T0 to hold fixed (e.g. from a spectroscopic orbit).
    """
    sig = ep.sig if sig is None else sig
    fix = fix or {}
    base_w = _base_design(ep) / sig[:, None]
    yw = ep.w / sig

    def unpack(x):
        it = iter(x)
        P = fix["P"] if "P" in fix else P0 * np.exp(next(it))
        if "e" in fix:
            e = fix["e"]
        else:
            ex, ey = next(it), next(it)
            e = min(np.hypot(ex, ey), 0.98)
        T0 = fix["T0"] if "T0" in fix else next(it) * P
        return P, e, T0

    def res(x):
        P, e, T0 = unpack(x)
        return _solve_at(ep, base_w, yw, sig, P, e, T0)[1]

    e_list = [fix["e"]] if "e" in fix else list(e_grid)
    ph_list = [0.0] if "T0" in fix else list(np.arange(n_phase) / n_phase)
    if all(k in fix for k in ("P", "e", "T0")):
        r = res([])
        return float(r @ r), np.array([])
    results = []
    for e0 in e_list:
        for ph in ph_list:
            x0, lo, hi = [], [], []
            if "P" not in fix:
                x0.append(0.0); lo.append(-p_window); hi.append(p_window)
            if "e" not in fix:
                x0 += [e0, 0.0]; lo += [-0.98, -0.98]; hi += [0.98, 0.98]
            if "T0" not in fix:
                x0.append(ph); lo.append(ph - 0.75); hi.append(ph + 0.75)
            try:
                o = least_squares(res, x0, bounds=(lo, hi), x_scale=0.05, max_nfev=40)
            except Exception:
                continue
            results.append((2 * o.cost, o.x))
    results.sort(key=lambda z: z[0])
    return results[0]


def _campbell_residuals(ep, sig, rv=None):
    """Residual function in the full nonlinear 12 (+2) parameter space, for covariances.

    Parameters: dalpha, ddelta, plx, pmra, pmdec, log P, e cos w, e sin w, phase0, a0, cos i, Omega
    (+ gamma, + log jitter-free) ; if rv is given, the RV curve of the photocentre is included
    assuming a dark companion (photocentre orbit = primary orbit).
    """
    base = _base_design(ep)
    s, c = np.sin(ep.theta), np.cos(ep.theta)

    def res(x):
        lin = x[:5]
        P = np.exp(x[5])
        e = min(np.hypot(x[6], x[7]), 0.985)
        om = np.arctan2(x[7], x[6])
        T0 = x[8] * P
        a0, inc, Om = x[9], np.arccos(np.clip(x[10], -1, 1)), x[11]
        A, B, F, G = campbell_to_thiele_innes(a0, inc, om, Om)
        X, Y, _ = xy(ep.t, P, e, T0)
        model = base @ lin + (B * X + G * Y) * s + (A * X + F * Y) * c
        r = (ep.w - model) / sig
        if rv is not None:
            tr, v, sv = rv
            E = kepler_E(2 * np.pi * (tr - T0) / P, e)
            nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
            K = K_CONST * (a0 / lin[2]) * np.sin(inc) / (P * np.sqrt(1 - e * e))
            vm = x[12] + K * (np.cos(nu + om) + e * np.cos(om))
            r = np.concatenate([r, (v - vm) / sv])
        return r

    return res


def fit_orbit(ep: Epochs, periods=None, n_peaks=4, fix=None, rv=None, min_period=10.0, verbose=False) -> OrbitFit | None:
    """Blind (or anchored) photocentre-orbit fit.

    rv: optional (t [days since J2017.5], v [km/s], sigma [km/s]) used in the final joint
        refinement under the dark-companion assumption.
    """
    if len(ep) < 16:
        return None
    _, chi2_single, _ = fit_single(ep)
    span = ep.t.max() - ep.t.min()
    sig = ep.sig.copy()
    fix = fix or {}
    if "P" in fix:
        cands = [fix["P"]]
    else:
        if periods is None:
            fmin, fmax = 1.0 / (1.6 * span), 1.0 / min_period
            periods = 1.0 / np.arange(fmin, fmax, 0.2 / span)
        pg = circular_periodogram(ep, periods, sig)
        order = np.argsort(pg)
        cands = []
        for i in order:  # distinct local minima
            if all(abs(np.log(periods[i] / p)) > 0.05 for p in cands):
                cands.append(periods[i])
            if len(cands) >= n_peaks:
                break
    best = None
    for P0 in cands:
        chi2, x = refine(ep, P0, sig, fix=fix)
        if best is None or chi2 < best[0]:
            best = (chi2, x, P0)
    chi2, x, P0 = best
    it = iter(x)
    P = fix["P"] if "P" in fix else P0 * np.exp(next(it))
    if "e" in fix:
        e = fix["e"]
    else:
        ex, ey = next(it), next(it)
        e = min(np.hypot(ex, ey), 0.98)
    T0 = fix["T0"] if "T0" in fix else next(it) * P
    # excess-noise (jitter) so that the orbital model has reduced chi2 of one
    dof = max(len(ep) - 12, 1)
    jitter = 0.0
    if chi2 / dof > 1.0:
        lo, hi = 0.0, 50.0 * np.median(ep.sig) + 5.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            s2 = np.sqrt(ep.sig**2 + mid**2)
            c = _pack(ep, s2, P, e, T0, 0, mid).chi2
            lo, hi = (mid, hi) if c / dof > 1.0 else (lo, mid)
        jitter = 0.5 * (lo + hi)
        sig = np.sqrt(ep.sig**2 + jitter**2)
    fit = _pack(ep, sig, P, e, T0, chi2_single, jitter)
    fit.extra["chi2_single_scaled"] = float(np.sum(((ep.w - _base_design(ep) @ fit_single(Epochs(ep.t, ep.w, sig, ep.theta, ep.f, ep.n_ccd))[0]) / sig) ** 2))
    # full nonlinear polish + covariance
    res = _campbell_residuals(ep, sig, rv)
    x0 = list(fit.lin[:5]) + [np.log(fit.P), fit.e * np.cos(fit.omega), fit.e * np.sin(fit.omega), fit.T0 / fit.P,
                              fit.a0, np.cos(fit.inc), fit.Omega]
    if rv is not None:
        x0.append(np.average(rv[1], weights=1 / rv[2] ** 2))
    try:
        o = least_squares(res, x0, x_scale="jac", max_nfev=400)
        J = o.jac
        cov = np.linalg.pinv(J.T @ J)
        fit.cov = cov
        fit.extra["x"] = o.x
        fit.extra["chi2_full"] = float(2 * o.cost)
        xs = np.random.default_rng(1).multivariate_normal(o.x, cov, size=4000)
        Ps = np.exp(xs[:, 5])
        a0s, plxs = np.abs(xs[:, 9]), xs[:, 2]
        good = plxs > 0
        fm = (a0s[good] / plxs[good]) ** 3 / (Ps[good] / YEAR) ** 2
        fit.extra["a0_err"] = float(np.sqrt(cov[9, 9]))
        fit.extra["P_err"] = float(np.sqrt(cov[5, 5]) * fit.P)
        fit.extra["plx_err"] = float(np.sqrt(cov[2, 2]))
        fit.extra["fm_p16"], fit.extra["fm_p50"], fit.extra["fm_p84"] = (float(v) for v in np.percentile(fm, [16, 50, 84])) if good.sum() > 100 else (np.nan,) * 3
        if rv is not None or abs(o.x[5] - np.log(fit.P)) < 0.02:
            xo = o.x
            fit.extra["polished"] = dict(P=float(np.exp(xo[5])), e=float(np.hypot(xo[6], xo[7])), a0=float(abs(xo[9])),
                                         inc=float(np.degrees(np.arccos(np.clip(xo[10], -1, 1)))), parallax=float(xo[2]),
                                         gamma=float(xo[12]) if rv is not None else None)
    except Exception as ex:  # keep the variable-projection solution
        fit.extra["polish_error"] = repr(ex)
    return fit


def dark_companion_mass(fm, m1):
    """Solve m2^3 / (m1 + m2)^2 = fm for m2 (dark companion, photocentre = primary)."""
    fm, m1 = float(fm), float(m1)
    if not np.isfinite(fm) or fm <= 0:
        return np.nan
    m2 = max(fm, 1e-3)
    for _ in range(200):
        g = m2**3 / (m1 + m2) ** 2 - fm
        dg = (3 * m2**2 * (m1 + m2) - 2 * m2**3) / (m1 + m2) ** 3
        step = g / dg
        m2 -= step
        if abs(step) < 1e-10:
            break
    return m2


def thiele_innes_to_campbell_vec(A, B, F, G):
    """Vectorised version returning arrays (a0, inclination [rad])."""
    k = 0.5 * (A * A + B * B + F * F + G * G)
    m = A * G - B * F
    j = np.sqrt(np.maximum(k * k - m * m, 0.0))
    a = np.sqrt(k + j)
    return a, np.arccos(np.clip(m / (a * a), -1, 1))


def fit_anchored(ep: Epochs, P, e, T0, sig=None, n_mc=2000):
    """Photocentre orbit with (P, e, T0) held fixed, e.g. from a spectroscopic orbit.

    Purely linear (5 astrometric + 4 Thiele-Innes parameters). Returns a dict with the Campbell
    elements, the chi2 improvement over a single star and, if n_mc > 0, Monte Carlo samples.
    """
    sig = ep.sig if sig is None else sig
    base = _base_design(ep)
    D = np.hstack([base, _orbit_design(ep, P, e, T0)])
    b5, chi2_5, _ = _wls(base, ep.w, sig)
    b9, chi2_9, Dw = _wls(D, ep.w, sig)
    dof = max(len(ep) - 9, 1)
    scale = max(chi2_9 / dof, 1.0)  # inflate errors if the orbital model leaves excess scatter
    a0, inc, om, Om = thiele_innes_to_campbell(*b9[5:9])
    cov = np.linalg.pinv(Dw.T @ Dw) * scale
    ti, cti = b9[5:9], cov[5:9, 5:9]
    out = dict(n=len(ep), chi2_single=chi2_5, chi2_orbit=chi2_9, dchi2=(chi2_5 - chi2_9) / scale, scale=scale,
               parallax=b9[2], parallax_err=float(np.sqrt(cov[2, 2])), pmra=b9[3], pmdec=b9[4], a0=a0,
               inc=float(np.degrees(inc)), omega=float(np.degrees(om)), Omega=float(np.degrees(Om)), ti=ti, ti_cov=cti,
               ti_stat=float(ti @ np.linalg.pinv(cti) @ ti))
    if n_mc:
        xs = np.random.default_rng(7).multivariate_normal(b9, cov, size=n_mc)
        sa, si = thiele_innes_to_campbell_vec(xs[:, 5], xs[:, 6], xs[:, 7], xs[:, 8])
        out.update(a0_p16=float(np.percentile(sa, 16)), a0_p84=float(np.percentile(sa, 84)),
                   inc_p16=float(np.degrees(np.percentile(si, 16))), inc_p84=float(np.degrees(np.percentile(si, 84))),
                   sin_i_samples=np.sin(si), a0_samples=sa, parallax_samples=xs[:, 2])
    return out


def scan_angle_chi2(ep: Epochs, sig=None, harmonics=(2, 3, 4)):
    """chi2 of a single star plus a time-independent centroid bias that depends on scan angle.

    Partially resolved doubles shift the along-scan centroid as a function of scan direction,
    which mimics an orbit at the scanning-law periods (Holl et al. 2023). A real orbit should
    beat this model clearly.
    """
    sig = ep.sig if sig is None else sig
    cols = [f(k * ep.theta) for k in harmonics for f in (np.cos, np.sin)]
    return _wls(np.column_stack([_base_design(ep)] + cols), ep.w, sig)[1]
