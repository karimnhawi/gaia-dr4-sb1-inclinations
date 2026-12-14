"""N-body (REBOUND, IAS15) eclipse times for the hierarchical triple (A = F star, B = Ba + Bb eclipsing pair).

Frame: x, y on the sky, +z away from the observer (so RV = +v_z and z = r sin(omega + f) sin i).
The outer orbit is given as the orbit of A relative to the pair's centre of mass (same omega as A's RV orbit).
Eclipses = minima of the pair's projected separation; observed time = geometric time + z_Bcom / c.

model_times(...) returns, for the requested windows, arrays of eclipse times with and without the light-time
term and a Keplerian (unperturbed) reference so that the dynamical part can be isolated.
"""
import numpy as np
import rebound
from scipy.interpolate import CubicSpline

AU_LIGHT_DAYS = 499.004784 / 86400.0
GAUSS_K2 = 0.01720209895 ** 2   # G in AU^3 / (Msun day^2)


def make_sim(t_ref, P_in, mA, m1, m2, P_out, e_out, om_out, Tp_out, i_out, Om_out=0.0,
             i_in=None, Om_in=None, lam_in=0.0, e_in=0.0, om_in=0.0):
    sim = rebound.Simulation()
    sim.G = GAUSS_K2
    sim.t = t_ref
    i_in = i_out if i_in is None else i_in
    Om_in = Om_out if Om_in is None else Om_in
    sim.add(m=m1)
    sim.add(m=m2, P=P_in, e=e_in, inc=np.radians(i_in), Omega=np.radians(Om_in), omega=np.radians(om_in), l=lam_in)
    M_out = 2 * np.pi * (t_ref - Tp_out) / P_out
    sim.add(m=mA, P=P_out, e=e_out, inc=np.radians(i_out), Omega=np.radians(Om_out), omega=np.radians(om_out), M=M_out)
    sim.move_to_com()
    sim.integrator = 'ias15'
    return sim


def conj_times(ts, x, y, vx, vy, zc):
    """minima of projected separation from sampled relative positions; returns times and z of pair CoM there"""
    g = x * vx + y * vy
    s2 = x ** 2 + y ** 2
    out_t, out_z = [], []
    cs = CubicSpline(ts, g)
    cz = CubicSpline(ts, zc)
    idx = np.where((g[:-1] < 0) & (g[1:] >= 0))[0]
    for k in idx:
        # root of the spline between samples k, k+1
        a, b = ts[k], ts[k + 1]
        for _ in range(40):
            mid = 0.5 * (a + b)
            if cs(mid) < 0:
                a = mid
            else:
                b = mid
        tc = 0.5 * (a + b)
        out_t.append(tc)
        out_z.append(float(cz(tc)))
    out_t, out_z = np.array(out_t), np.array(out_z)
    # keep conjunctions (small separation), not the separation minima that can't exist at quadrature
    sep = np.interp(out_t, ts, np.sqrt(s2))
    keep = sep < 0.5 * np.sqrt(s2).max()
    return out_t[keep], out_z[keep]


def model_times(windows, P_in, mA, m1, m2, P_out, e_out, om_out, Tp_out, i_out, nsamp=60, **kw):
    """eclipse times (geometric and with light time) inside the given [(t0, t1), ...] windows."""
    t_ref = windows[0][0] - 1.0
    sim = make_sim(t_ref, P_in, mA, m1, m2, P_out, e_out, om_out, Tp_out, i_out, **kw)
    res_t, res_z = [], []
    dt = P_in / nsamp
    for (w0, w1) in windows:
        ts = np.arange(w0 - 0.5, w1 + 0.5, dt)
        arr = np.empty((len(ts), 5))
        for j, tt in enumerate(ts):
            sim.integrate(tt, exact_finish_time=1)
            p0, p1 = sim.particles[0], sim.particles[1]
            arr[j] = (p1.x - p0.x, p1.y - p0.y, p1.vx - p0.vx, p1.vy - p0.vy, (m1 * p0.z + m2 * p1.z) / (m1 + m2))
        tc, zc = conj_times(ts, *arr.T)
        m = (tc >= w0) & (tc <= w1)
        res_t.append(tc[m])
        res_z.append(zc[m])
    tg = np.concatenate(res_t)
    zz = np.concatenate(res_z)
    return tg, tg + zz * AU_LIGHT_DAYS, zz


def kepler_inner_times(windows, P_in, T0):
    out = []
    for (w0, w1) in windows:
        n0 = np.ceil((w0 - T0) / (P_in / 2))
        n1 = np.floor((w1 - T0) / (P_in / 2))
        out.append(T0 + np.arange(n0, n1 + 1) * P_in / 2)
    return np.concatenate(out)


def companion_mass(fm, mA, i_deg):
    """solve fm = (mB sin i)^3 / (mA + mB)^2 for mB (vectorised)"""
    s3 = np.sin(np.radians(i_deg)) ** 3
    mB = np.full(np.broadcast(fm, mA, i_deg).shape, 1.0)
    fm, mA, s3 = np.broadcast_arrays(fm, mA, s3)
    for _ in range(100):
        f = mB ** 3 * s3 - fm * (mA + mB) ** 2
        df = 3 * mB ** 2 * s3 - 2 * fm * (mA + mB)
        mB = mB - f / df
    return mB
