"""Download the row groups listed in data/grb/be/plan.csv (from be_survey.py rank) and keep the
bright stars in them (per-transit G between 7.9 and 10.1). Resumable."""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{D}/cache')
sys.path.insert(0, ROOT)
import pandas as pd, pyarrow.compute as pc, pyarrow.parquet as pq
from bhsearch import gdr4, io
plan = pd.read_csv(f'{D}/be/plan.csv')
os.makedirs(f'{D}/be/groups', exist_ok=True)
for r in plan.itertuples():
    name = r.key.split('/')[-1].replace('.parquet', '')
    out = f'{D}/be/groups/{name}_g{r.g}.parquet'
    if os.path.exists(out): continue
    t0 = time.time()
    for attempt in range(5):
        try:
            with gdr4._open(r.key) as f:
                t = pq.ParquetFile(f).read_row_group(r.g, columns=io.ASTRO_COLUMNS)
            break
        except Exception as e:
            print(f'  retry {attempt}: {e!r}'[:200], flush=True); time.sleep(15)
    else:
        continue
    b = t.filter(pc.and_(pc.greater(t['g_mag'], 7.9), pc.less(t['g_mag'], 10.1)))
    pq.write_table(b, out + '.tmp'); os.replace(out + '.tmp', out)
    ids = set(b['source_id'].to_pylist()); want = set(map(int, str(r.ids).split()))
    print(f'{name} g{r.g}: {len(ids)} bright stars, Be stars found {len(want & ids)}/{len(want)}, {time.time()-t0:.0f} s', flush=True)
print('DONE', flush=True)
