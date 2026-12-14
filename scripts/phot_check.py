"""Epoch photometry check: variability folded on the orbital period (eclipses / ellipsoidal)."""
import sys, numpy as np, pyarrow.parquet as pq, pyarrow as pa
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4
D = sys.argv[1]; args = sys.argv[2:]
pairs = [(int(args[i]), float(args[i + 1])) for i in range(0, len(args), 2)]
t = gdr4.fetch_sources('Photometry/EpochPhotometry', [p[0] for p in pairs])
pq.write_table(t, f'{D}/vet/epoch_phot_{pairs[0][0]}_{len(pairs)}.parquet')
print('columns:', t.schema.names)
for sid, P in pairs:
    r = t.filter(pa.compute.equal(t['source_id'], sid)).to_pylist()
    print('=' * 80); print(sid, 'P =', P, 'rows', len(r))
    if not r:
        continue
    row = r[0]
    for band in ('g', 'bp', 'rp'):
        tk = next((k for k in row if k.startswith(band + '_') and 'time' in k), None)
        fk = next((k for k in row if k.startswith(band + '_') and k.endswith('flux')), None)
        ek = next((k for k in row if k.startswith(band + '_') and 'flux_error' in k), None)
        if tk is None or fk is None:
            continue
        if isinstance(row[tk], list):
            tt = np.array([x if x is not None else np.nan for x in row[tk]], float); ff = np.array([x if x is not None else np.nan for x in row[fk]], float)
            ee = np.array([x if x is not None else np.nan for x in row[ek]], float) if ek else np.ones_like(ff)
        else:
            tt = np.array([x[tk] for x in r], float); ff = np.array([x[fk] for x in r], float); ee = np.array([x[ek] for x in r], float)
        ok = np.isfinite(tt) & np.isfinite(ff) & (ff > 0)
        tt, ff, ee = tt[ok], ff[ok], ee[ok]
        mag = -2.5 * np.log10(ff); mag -= np.median(mag)
        # robust clip
        mad = 1.4826 * np.median(np.abs(mag)); keep = np.abs(mag) < 6 * max(mad, 1e-3)
        tt, mag = tt[keep], mag[keep]
        out = [f'{band.upper()}: n={len(mag)} rms={np.std(mag)*1000:.1f} mmag']
        for name, per in (('P', P), ('P/2', P / 2)):
            ph = 2 * np.pi * tt / per
            Dm = np.column_stack([np.ones_like(tt), np.cos(ph), np.sin(ph)])
            b, res, *_ = np.linalg.lstsq(Dm, mag, rcond=None)
            amp = np.hypot(b[1], b[2]); rr = mag - Dm @ b
            # significance by comparing with amplitudes at random nearby periods
            rng = np.random.default_rng(1); amps = []
            for _ in range(300):
                pr = per * np.exp(rng.uniform(-0.5, 0.5))
                if abs(np.log(pr / per)) < 0.05: continue
                p2 = 2 * np.pi * tt / pr; D2 = np.column_stack([np.ones_like(tt), np.cos(p2), np.sin(p2)])
                b2 = np.linalg.lstsq(D2, mag, rcond=None)[0]; amps.append(np.hypot(b2[1], b2[2]))
            out.append(f'{name}: semi-amp {amp*1000:.1f} mmag (random periods: median {np.median(amps)*1000:.1f}, 95th pct {np.percentile(amps,95)*1000:.1f}), residual rms {np.std(rr)*1000:.1f}')
        print('  ' + ' | '.join(out))
