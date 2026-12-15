"""Which parquet row group holds each comparison candidate, and how big is it (footers only)."""
import os, sys, json, time
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{D}/cache')
sys.path.insert(0, ROOT)
import pandas as pd, pyarrow.parquet as pq
from bhsearch import gdr4, io
d = pd.read_csv(f'{D}/comparison_candidates.csv')
lst = gdr4.listing(gdr4.EPOCH_ASTROMETRY)
d['region'] = [gdr4.region_of(s, lst) for s in d.source_id]
regions = sys.argv[1:] or list(d.region.value_counts().index)
path = f'{D}/cache/rowgroups.json'
meta = json.load(open(path)) if os.path.exists(path) else {}
for region in regions:
    for key, size in lst[region]:
        if key in meta: continue
        t0 = time.time()
        with gdr4._open(key) as f:
            pf = pq.ParquetFile(f); md = pf.metadata
            col = pf.schema_arrow.names.index('source_id')
            want = [pf.schema_arrow.names.index(c) for c in io.ASTRO_COLUMNS]
            rows = []
            for g in range(md.num_row_groups):
                rg = md.row_group(g); st = rg.column(col).statistics
                rows.append([st.min, st.max, rg.num_rows, rg.total_byte_size, sum(rg.column(i).total_compressed_size for i in range(rg.num_columns)), sum(rg.column(i).total_compressed_size for i in range(rg.num_columns) if md.schema.column(i).path.split('.')[0] in io.ASTRO_COLUMNS)])
        meta[key] = rows
        json.dump(meta, open(path, 'w'))
        print(f'{key.split("/")[-1]}: {len(rows)} groups, {size/2**20:.0f} MB, {time.time()-t0:.0f} s', flush=True)
