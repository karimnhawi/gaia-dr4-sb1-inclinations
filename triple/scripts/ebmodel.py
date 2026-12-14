"""Light-curve model for a diluted, circular eclipsing binary of two limb-darkened spheres.

Flux (normalised to the total light of the system, F star included):
    F(t) = 1 - L1 * B1(t) - L2 * B2(t)
B_j = fraction of star j's light hidden by the other star (numerical integration over annuli, quadratic LD).
Phase 0 = star 1 eclipsed by star 2 ("primary"), phase 0.5 = star 2 eclipsed.
Radii r1, r2 are in units of the orbital separation a.
"""
import numpy as np

NANN = 400


def blocked(d, r_occ, r_ecl, u1, u2, n=NANN):
    """fraction of the eclipsed star's (radius r_ecl, quadratic LD) flux hidden by a disk of radius r_occ at sky
    separation d (all in units of a). Vectorised over d."""
    d = np.atleast_1d(np.asarray(d, float))
    out = np.zeros_like(d)
    m = d < r_occ + r_ecl
    if not m.any():
        return out
    r = (np.arange(n) + 0.5) / n * r_ecl
    mu = np.sqrt(np.clip(1 - (r / r_ecl) ** 2, 0, 1))
    I = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2
    w = I * 2 * np.pi * r * (r_ecl / n)
    tot = w.sum()
    dd = np.maximum(d[m][:, None], 1e-12)
    c = (r[None, :] ** 2 + dd ** 2 - r_occ ** 2) / (2 * r[None, :] * dd)
    frac = np.arccos(np.clip(c, -1, 1)) / np.pi        # covered fraction of each annulus
    out[m] = (frac * w[None, :]).sum(1) / tot
    return out


def flux(t, T0, P, inc_deg, r1, r2, L1, L2, u=(0.3, 0.3, 0.3, 0.3), exp_s=0.0, nsub=1):
    """model flux at times t (days). u = (u1a, u2a, u1b, u2b) quadratic LD for star 1 and star 2."""
    t = np.asarray(t, float)
    if nsub > 1 and exp_s > 0:
        off = (np.arange(nsub) + 0.5) / nsub - 0.5
        tt = (t[:, None] + off[None, :] * exp_s / 86400.0).ravel()
        return flux(tt, T0, P, inc_deg, r1, r2, L1, L2, u).reshape(len(t), nsub).mean(1)
    ph = 2 * np.pi * (t - T0) / P
    ci = np.cos(np.radians(inc_deg))
    d = np.sqrt(np.sin(ph) ** 2 + (ci * np.cos(ph)) ** 2)
    front2 = np.cos(ph) > 0          # star 2 in front near phase 0
    f = np.ones_like(t)
    m1 = front2 & (d < r1 + r2)
    m2 = (~front2) & (d < r1 + r2)
    if m1.any():
        f[m1] -= L1 * blocked(d[m1], r2, r1, u[0], u[1])
    if m2.any():
        f[m2] -= L2 * blocked(d[m2], r1, r2, u[2], u[3])
    return f


def kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def true_anom(t, P, e, Tp):
    M = 2 * np.pi * (t - Tp) / P
    E = kepler_E(np.mod(M, 2 * np.pi), e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


AU_KMS_DAY = 1.495978707e8 / 86400.0   # 1 AU/day in km/s
AU_LIGHT_DAYS = 499.004784 / 86400.0   # light travel time across 1 AU in days


def rv(t, P, e, K, om_deg, Tp, g=0.0):
    nu = true_anom(t, P, e, Tp)
    om = np.radians(om_deg)
    return g + K * (np.cos(nu + om) + e * np.cos(om))


def z_los(t, P, e, K, om_deg, Tp):
    """line-of-sight position (AU, positive = away from observer) of the star whose RV curve this is,
    relative to the system barycentre; dz/dt = RV - gamma."""
    nu = true_anom(t, P, e, Tp)
    om = np.radians(om_deg)
    asini = K * P * np.sqrt(1 - e ** 2) / (2 * np.pi * AU_KMS_DAY)   # AU
    r = asini * (1 - e ** 2) / (1 + e * np.cos(nu))
    return r * np.sin(nu + om)


def ltte_pair(t, P, e, K, om_deg, Tp, ratio):
    """light-travel-time delay (days) of the inner pair, which moves opposite to the F star scaled by
    ratio = M_F / M_pair. Positive = eclipse observed later."""
    return -ratio * z_los(t, P, e, K, om_deg, Tp) * AU_LIGHT_DAYS
