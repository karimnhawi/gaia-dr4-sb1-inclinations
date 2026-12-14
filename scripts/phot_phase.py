"""Phase of the photometric modulation relative to the orbit of the visible star.

theta = true anomaly + omega of the visible star: RV = gamma + K cos(theta) (+ e term).
  theta =  90 deg: visible star farthest (superior conjunction; its companion-facing side toward us)
  theta = 270 deg: visible star nearest
Irradiation by a hot luminous companion -> brightest at theta = 90.
Ellipsoidal distortion -> faintest at both 90 and 270 (brightest at 0 and 180).
"""
import sys, glob, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch.orbit import kepler_E, J2010_TO_REF_DAYS
D, sid = sys.argv[1], int(sys.argv[2])
ch = np.load(f'{D}/vet/chain_{sid}.npy').astype(float)
x = np.median(ch, axis=0); P = np.exp(x[5]); e = np.hypot(x[6], x[7]); om = np.arctan2(x[7], x[6]); T0 = x[8] * P
f = [p for p in glob.glob(f'{D}/vet/epoch_phot_*.parquet')]
t = None
for p in f:
    tt = pq.read_table(p); tt = tt.filter(pc.equal(tt['source_id'], sid))
    if tt.num_rows: t = tt.to_pandas()
print(sid, f'P={P:.3f} e={e:.3f} omega={np.degrees(om)%360:.1f}')
for band in ('g', 'bp', 'rp'):
    d = t[[f'{band}_obs_time', f'{band}_flux', f'{band}_flux_error']].dropna()
    tm = d[f'{band}_obs_time'].values - J2010_TO_REF_DAYS
    mag = -2.5 * np.log10(d[f'{band}_flux'].values); mag -= np.median(mag)
    keep = np.abs(mag) < 6 * max(1.4826 * np.median(np.abs(mag)), 1e-3); tm, mag = tm[keep], mag[keep]
    E = kepler_E(2 * np.pi * (tm - T0) / P, e); nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2)); th = nu + om
    Dm = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
    b, *_ = np.linalg.lstsq(Dm, mag, rcond=None); r = mag - Dm @ b
    cov = np.linalg.inv(Dm.T @ Dm) * r.var(ddof=5); err = np.sqrt(np.diag(cov))
    a1 = np.hypot(b[1], b[2]); a2 = np.hypot(b[3], b[4])
    # brightness = -mag; phase of maximum light of each harmonic
    th1 = np.degrees(np.arctan2(-b[2], -b[1])) % 360
    th2 = (np.degrees(np.arctan2(-b[4], -b[3])) / 2) % 180
    print(f'  {band.upper():2s} n={len(mag)} | once per orbit: {a1*1000:.1f}+-{np.hypot(err[1],err[2])/np.sqrt(2)*1000:.1f} mmag, brightest at theta={th1:.0f} deg | twice per orbit: {a2*1000:.1f}+-{np.hypot(err[3],err[4])/np.sqrt(2)*1000:.1f} mmag, brightest at theta={th2:.0f} and {th2+180:.0f} deg | residual rms {r.std()*1000:.1f} mmag')
    # binned light curve
    bins = np.linspace(0, 360, 13); thd = np.degrees(th) % 360
    print('     theta bin centres:', (bins[:-1] + 15).astype(int).tolist()); print('     mean mmag       :', [int(round(mag[(thd >= lo) & (thd < hi)].mean() * 1000)) if ((thd >= lo) & (thd < hi)).any() else None for lo, hi in zip(bins[:-1], bins[1:])])
