"""Download whole row groups of the DR4 epoch astrometry near HESS J0632+057 and keep the
bright stars in them (per-transit G between 7.9 and 10.1). Resumable; usage: fetch_groups.py REGION [MAX_GROUPS]"""
import os, sys, time
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{D}/cache')
sys.path.insert(0, ROOT)
import pyarrow.compute as pc, pyarrow.parquet as pq
from bhsearch import gdr4, io
region = sys.argv[1]; cap = int(sys.argv[2]) if len(sys.argv) > 2 else 99
lst = gdr4.listing(gdr4.EPOCH_ASTROMETRY)
os.makedirs(f'{D}/groups', exist_ok=True)
done = 0
for key, size in lst[region]:
    name = key.split('/')[-1].replace('.parquet', '')
    with gdr4._open(key) as f:
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            out = f'{D}/groups/{name}_g{g}.parquet'
            if os.path.exists(out): continue
            if done >= cap: sys.exit(0)
            t0 = time.time()
            for attempt in range(4):
                try:
                    t = pf.read_row_group(g, columns=io.ASTRO_COLUMNS); break
                except Exception as e:
                    print(f'  retry {attempt}: {e!r}', flush=True); time.sleep(10)
            else:
                continue
            gm = t['g_mag']
            b = t.filter(pc.and_(pc.greater(gm, 7.9), pc.less(gm, 10.1)))
            pq.write_table(b, out + '.tmp'); os.replace(out + '.tmp', out)
            done += 1
            print(f'{name} g{g}: {t.num_rows} rows -> {b.num_rows} bright rows, {len(set(b["source_id"].to_pylist()))} bright stars, {time.time()-t0:.0f} s', flush=True)
print('DONE', flush=True)
