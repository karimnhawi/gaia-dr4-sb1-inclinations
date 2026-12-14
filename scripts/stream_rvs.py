"""Whole-sky pass over the DR4 per-transit RVS velocities (RvsEpochParametersSingle, ~0.32 TB).

For every source with valid epochs it writes one summary row (n, weighted mean, chi2 about the
mean, peak-to-peak, median error, time span). It keeps the epochs themselves only for sources
whose velocity clearly changes (chi2/dof > --chi2 and peak-to-peak > --ptp km/s) or whose mean
|RV| exceeds --fast km/s. Resumable, one output pair per input file; run several shards.
"""
import argparse, io as _io, os, sys, time, urllib.parse, urllib.request
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--shard', default='0/1')
ap.add_argument('--chi2', type=float, default=8.0)
ap.add_argument('--ptp', type=float, default=20.0)
ap.add_argument('--fast', type=float, default=250.0)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
os.makedirs(f'{a.out}/summary', exist_ok=True); os.makedirs(f'{a.out}/epochs', exist_ok=True)
COLS = ['source_id', 'rv_validity_flag', 'radial_velocity', 'radial_velocity_error', 'obs_time_rv',
        'rv_outlier_probability', 'grvs_mag', 'rv_assumed_sb2', 'emission_lines', 'vbroad', 'expected_sig_to_noise']
keys = sorted(k for v in gdr4.listing(gdr4.EPOCH_RVS).values() for k, _ in v)
i, n = map(int, a.shard.split('/'))
keys = keys[i::n][:a.limit or None]


def download(key):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(gdr4.CDN + urllib.parse.quote(key), timeout=300) as r:
                return r.read()
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise IOError('failed ' + key)


def num(t, c, dt=np.float64):
    return t[c].to_numpy(zero_copy_only=False).astype(dt)


def reduce(buf):
    t = pq.read_table(_io.BytesIO(buf), columns=COLS)
    t = t.filter(pc.fill_null(t['rv_validity_flag'], False))
    t = t.filter(pc.and_(pc.is_finite(t['radial_velocity']), pc.greater(pc.fill_null(t['radial_velocity_error'], 0), 0)))
    if t.num_rows == 0:
        return None, None
    sid = num(t, 'source_id', np.int64); rv = num(t, 'radial_velocity'); er = num(t, 'radial_velocity_error'); tt = num(t, 'obs_time_rv')
    us, inv = np.unique(sid, return_inverse=True)
    w = 1 / er**2
    cnt = np.bincount(inv); sw = np.bincount(inv, w); mean = np.bincount(inv, w * rv) / sw
    chi2 = np.bincount(inv, w * (rv - mean[inv])**2)
    vmax = np.full(len(us), -np.inf); np.maximum.at(vmax, inv, rv)
    vmin = np.full(len(us), np.inf); np.minimum.at(vmin, inv, rv)
    tmax = np.full(len(us), -np.inf); np.maximum.at(tmax, inv, tt)
    tmin = np.full(len(us), np.inf); np.minimum.at(tmin, inv, tt)
    order = np.argsort(inv, kind='stable')
    med_err = np.array([np.median(x) for x in np.split(er[order], np.cumsum(cnt)[:-1])])
    gr = np.bincount(inv, np.nan_to_num(num(t, 'grvs_mag'), nan=0)) / np.maximum(np.bincount(inv, np.isfinite(num(t, 'grvs_mag'))), 1)
    sb2 = np.bincount(inv, num(t, 'rv_assumed_sb2', float)) / cnt
    eml = np.bincount(inv, np.nan_to_num(num(t, 'emission_lines', float))) / cnt
    dof = np.maximum(cnt - 1, 1)
    summ = pa.table({'source_id': us, 'n': cnt.astype(np.int16), 'rv_mean': mean.astype(np.float32), 'chi2_red': (chi2 / dof).astype(np.float32),
                     'ptp': (vmax - vmin).astype(np.float32), 'err_med': med_err.astype(np.float32), 'span': (tmax - tmin).astype(np.float32),
                     'grvs': gr.astype(np.float32), 'frac_sb2': sb2.astype(np.float32), 'frac_eml': eml.astype(np.float32)})
    keep_src = ((chi2 / dof > a.chi2) & (vmax - vmin > a.ptp) & (cnt >= 6)) | (np.abs(mean) > a.fast)
    keep = keep_src[inv]
    ep = None
    if keep.any():
        f32 = lambda x: pa.array(x[keep].astype(np.float32))
        ep = pa.table({'source_id': sid[keep], 't': tt[keep], 'rv': f32(rv), 'rv_err': f32(er), 'p_out': f32(num(t, 'rv_outlier_probability')),
                       'grvs': f32(num(t, 'grvs_mag')), 'sb2': pa.array(num(t, 'rv_assumed_sb2', float)[keep] > 0.5),
                       'eml': pa.array(np.nan_to_num(num(t, 'emission_lines', float))[keep] > 0.5), 'vbroad': f32(num(t, 'vbroad'))})
    return summ, ep


t00 = time.time(); nb = 0; ns = 0; nk = 0
for j, key in enumerate(keys):
    name = key.split('/')[-1]
    sp, ep_p = f'{a.out}/summary/{name}', f'{a.out}/epochs/{name}'
    if os.path.exists(sp):
        continue
    buf = download(key); nb += len(buf)
    try:
        summ, ep = reduce(buf)
    except Exception as e:
        print('ERROR', name, repr(e), flush=True); continue
    del buf
    if ep is not None:
        pq.write_table(ep, ep_p + '.tmp', compression='zstd'); os.replace(ep_p + '.tmp', ep_p)
        nk += len(pc.unique(ep['source_id']))
    if summ is None:
        summ = pa.table({'source_id': pa.array([], pa.int64())})
    else:
        ns += summ.num_rows
    pq.write_table(summ, sp + '.tmp', compression='zstd'); os.replace(sp + '.tmp', sp)
    if j % 10 == 0:
        el = time.time() - t00
        print(f'[{a.shard}] {j+1}/{len(keys)} {name}: {ns} sources, {nk} kept with epochs, {nb/1e9:.1f} GB in {el/60:.1f} min ({nb/1e6/max(el,1):.0f} MB/s)', flush=True)
print('DONE', a.shard, ns, nk, flush=True)
