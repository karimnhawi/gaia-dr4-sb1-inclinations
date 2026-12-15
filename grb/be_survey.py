"""Be-star control sample: which row groups of the DR4 epoch astrometry hold the most bright Be stars.

  be_survey.py survey [MIN_BE]   read the parquet footers of every region with at least MIN_BE Be stars
  be_survey.py rank [N]          list the N row groups with the most Be stars (writes be/plan.csv)

Input: data/grb/be/simbad_be.csv (SIMBAD object type Be*, G = 8-10, with Gaia DR3 identifier and region).
"""
import os, sys, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{D}/cache')
sys.path.insert(0, ROOT)
import pandas as pd, pyarrow.parquet as pq
from bhsearch import gdr4, io
be = pd.read_csv(f'{D}/be/simbad_be.csv')
lst = gdr4.listing(gdr4.EPOCH_ASTROMETRY)
path = f'{D}/cache/rowgroups.json'
meta = json.load(open(path)) if os.path.exists(path) else {}
mode = sys.argv[1]
if mode == 'survey':
    vc = be.region.value_counts(); nmin = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    for region in vc[vc >= nmin].index:
        for key, size in lst[region]:
            if key in meta: continue
            t0 = time.time()
            for attempt in range(4):
                try:
                    with gdr4._open(key) as f:
                        pf = pq.ParquetFile(f); md = pf.metadata
                        names = pf.schema_arrow.names; col = names.index('source_id')
                        rows = []
                        for g in range(md.num_row_groups):
                            rg = md.row_group(g); st = rg.column(col).statistics
                            rows.append([st.min, st.max, rg.num_rows, rg.total_byte_size, sum(rg.column(i).total_compressed_size for i in range(rg.num_columns)),
                                         sum(rg.column(i).total_compressed_size for i in range(rg.num_columns) if md.schema.column(i).path.split('.')[0] in io.ASTRO_COLUMNS)])
                    break
                except Exception as e:
                    print(f'  retry {attempt}: {e!r}'[:200], flush=True); time.sleep(10)
            else:
                continue
            meta[key] = rows
            json.dump(meta, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
            print(f'{key.split("/")[-1]}: {len(rows)} groups, {size/2**20:.0f} MB, {time.time()-t0:.0f} s', flush=True)
    print('DONE', flush=True)
else:
    out = []
    for key, rows in meta.items():
        region = key.split('region=')[1].split('/')[0]
        b = be[be.region.astype(str) == region]
        for g, r in enumerate(rows):
            ids = b.source_id[(b.source_id >= r[0]) & (b.source_id <= r[1])]
            if len(ids): out.append(dict(key=key, g=g, n_be=len(ids), mb=r[5] / 2**20, ids=' '.join(map(str, ids))))
    p = pd.DataFrame(out).sort_values(['n_be', 'mb'], ascending=[False, True]).reset_index(drop=True)
    p['cum_be'] = p.n_be.cumsum(); p['cum_mb'] = p.mb.cumsum()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    p.head(n).to_csv(f'{D}/be/plan.csv', index=False)
    print(p[['n_be', 'mb', 'cum_be', 'cum_mb']].head(n).to_string()); print(len(p), 'row groups hold a Be star;', p.n_be.sum(), 'Be stars mapped')
