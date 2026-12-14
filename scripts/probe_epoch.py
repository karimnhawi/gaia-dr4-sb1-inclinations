import sys, time
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import gdr4
import pyarrow.parquet as pq
BH1 = 4373465352415301632
print('healpix', gdr4.healpix_string(BH1))
for prod in (gdr4.EPOCH_ASTROMETRY, gdr4.EPOCH_RVS):
    t0 = time.time(); lst = gdr4.listing(prod); r = gdr4.region_of(BH1, lst)
    print(prod, 'regions', len(lst), 'region', r, 'files', [(k.split('/')[-1], round(s/1e6)) for k, s in lst[r]], f'{time.time()-t0:.1f}s')
    key = lst[r][0][0]
    with gdr4._open(key) as f:
        pf = pq.ParquetFile(f); md = pf.metadata
        print(' rows', md.num_rows, 'row groups', md.num_row_groups, 'cols', md.num_columns)
        print(' schema:', [(n, str(tp)) for n, tp in zip(pf.schema_arrow.names, pf.schema_arrow.types)])
        ci = pf.schema_arrow.names.index('source_id')
        for g in list(range(min(3, md.num_row_groups))):
            rg = md.row_group(g); st = rg.column(ci).statistics
            print('  rg', g, rg.num_rows, round(rg.total_byte_size/1e6, 1), 'MB', st.min if st else None, st.max if st else None)
    t0 = time.time(); t = gdr4.fetch_sources(prod, [BH1], verbose=True)
    print(' fetched rows', t.num_rows, f'{time.time()-t0:.1f}s')
    pq.write_table(t, f'/tmp/bh1_{prod.split("/")[-1]}.parquet')
