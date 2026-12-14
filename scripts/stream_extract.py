"""One pass over a DR4 epoch product on the CDN, keeping only the sources we want.

astro mode: EpochAstrometryGoldenSample -> one binned row per (source, transit) for sources that
            are in the target list OR have agis_source_excess_noise >= --noise (blind lane).
rvs mode  : RvsEpochParametersSingle    -> valid epoch RVs for sources in the target list.
Resumable (one output file per input file); run several shards in parallel.
"""
import argparse, io as _io, os, sys, time, urllib.parse, urllib.request
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4
from bhsearch.io import _list10, ASTRO_COLUMNS, RV_COLUMNS
from bhsearch.orbit import bin_transits_arrays

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['astro', 'rvs'])
ap.add_argument('out')
ap.add_argument('--targets', help='.npy of int64 source_ids')
ap.add_argument('--noise', type=float, default=None, help='astro: also keep sources with excess noise >= this [mas]')
ap.add_argument('--min-transits', type=int, default=20)
ap.add_argument('--shard', default='0/1')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--only-target-regions', action='store_true', help='download only the region files that hold the targets')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
targets = pa.array(np.sort(np.load(a.targets)), type=pa.int64()) if a.targets else None
product = gdr4.EPOCH_ASTROMETRY if a.mode == 'astro' else gdr4.EPOCH_RVS
_lst = gdr4.listing(product)
keys = sorted(k for v in _lst.values() for k, _ in v)
if a.only_target_regions:
    _regs = {gdr4.region_of(int(x), _lst) for x in np.load(a.targets)}
    keys = sorted(k for r in _regs if r is not None for k, _ in _lst[r])
    print(len(_regs), 'regions,', len(keys), 'files to scan', flush=True)
i, n = map(int, a.shard.split('/'))
keys = keys[i::n]
if a.limit:
    keys = keys[:a.limit]


def download(key):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(gdr4.CDN + urllib.parse.quote(key), timeout=300) as r:
                return r.read()
        except Exception as e:
            time.sleep(5 * (attempt + 1))
    raise IOError('failed ' + key)


def do_astro(buf):
    t = pq.read_table(_io.BytesIO(buf), columns=ASTRO_COLUMNS)
    sid = t['source_id']
    mask = None
    if targets is not None:
        mask = pc.is_in(sid, value_set=targets)
    if a.noise is not None:
        m2 = pc.greater_equal(t['agis_source_excess_noise'], a.noise)
        mask = m2 if mask is None else pc.or_(mask, pc.fill_null(m2, False))
    t = t.filter(mask)
    if t.num_rows == 0:
        return None, 0
    arr = {k: _list10(t[k]) for k in ('obs_time_tcb', 'scan_pos_angle', 'centroid_pos_al', 'centroid_pos_error_al', 'used_by_agis_al')}
    d, valid = bin_transits_arrays(arr['obs_time_tcb'], t['obs_time_bary_corr'].to_numpy(zero_copy_only=False).astype(float),
                                   arr['scan_pos_angle'], t['parallax_factor_al'].to_numpy(zero_copy_only=False).astype(float),
                                   arr['centroid_pos_al'], arr['centroid_pos_error_al'], arr['used_by_agis_al'])
    s = t['source_id'].to_numpy()
    # drop sources with too few usable transits
    us, inv, cnt = np.unique(s[valid], return_inverse=True, return_counts=True)
    ok_src = set(us[cnt >= a.min_transits].tolist())
    keep = valid & np.isin(s, np.fromiter(ok_src, dtype=np.int64, count=len(ok_src)))
    f32 = lambda x: pa.array(x[keep].astype(np.float32))
    out = pa.table({
        'source_id': pa.array(s[keep]),
        't': pa.array(d['t'][keep]), 'w': pa.array(d['w'][keep]), 'sig': f32(d['sig']),
        'theta': f32(d['theta']), 'f': f32(d['f']), 'n_ccd': pa.array(d['n_ccd'][keep].astype(np.int8)),
        'excess_noise': f32(t['agis_source_excess_noise'].to_numpy(zero_copy_only=False).astype(float)),
        'g_mag': f32(t['g_mag'].to_numpy(zero_copy_only=False).astype(float)),
        'multipeak': pa.array(t['multipeak'].to_numpy(zero_copy_only=False).astype(float)[keep] > 0.5),
        'blended': pa.array(t['blended'].to_numpy(zero_copy_only=False).astype(float)[keep] > 0.5),
    })
    return out, len(ok_src)


def do_rvs(buf):
    t = pq.read_table(_io.BytesIO(buf), columns=RV_COLUMNS)
    t = t.filter(pc.is_in(t['source_id'], value_set=targets))
    t = t.filter(pc.fill_null(t['rv_validity_flag'], False))
    return (t if t.num_rows else None), len(pc.unique(t['source_id'])) if t.num_rows else 0


t00 = time.time(); nb = 0; nsrc = 0
for j, key in enumerate(keys):
    name = key.split('/')[-1]
    outp = os.path.join(a.out, name)
    if os.path.exists(outp) or os.path.exists(outp + '.empty'):
        continue
    buf = download(key); nb += len(buf)
    try:
        out, ns = (do_astro if a.mode == 'astro' else do_rvs)(buf)
    except Exception as e:
        print('ERROR', name, repr(e), flush=True); continue
    nsrc += ns
    if out is None:
        open(outp + '.empty', 'w').close()
    else:
        pq.write_table(out, outp + '.tmp', compression='zstd'); os.replace(outp + '.tmp', outp)
    if j % 20 == 0:
        el = time.time() - t00
        print(f'[{a.shard}] {j+1}/{len(keys)} {name} kept {ns} src; total {nsrc} src, {nb/1e9:.1f} GB in {el/60:.1f} min ({nb/1e6/max(el,1):.0f} MB/s)', flush=True)
print('DONE', a.shard, nsrc, 'sources', flush=True)
