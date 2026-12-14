"""SIMBAD lookup (CfA mirror) for Gaia source_ids: by identifier and by a 3-arcsec cone."""
import csv, io, sys, urllib.parse, urllib.request
import pyarrow.dataset as ds, pyarrow.compute as pc
D = sys.argv[1]; ids = [int(x) for x in sys.argv[2:]]
URL = 'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'


def tap(q):
    data = urllib.parse.urlencode(dict(request='doQuery', lang='adql', format='csv', query=q)).encode()
    for _ in range(4):
        try:
            return list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL, data, timeout=60).read().decode())))
        except Exception as e:
            err = e
    return [{'error': repr(err)}]


t = ds.dataset(f'{D}/derived_sources_rv.parquet').to_table(columns=['source_id', 'ra', 'dec'], filter=pc.field('source_id').isin(ids)).to_pandas()
for _, r in t.iterrows():
    sid = int(r.source_id)
    a = tap(f"SELECT b.main_id, b.otype, b.sp_type, b.nbref FROM basic AS b JOIN ident AS i ON i.oidref=b.oid WHERE i.id IN ('Gaia DR3 {sid}','Gaia DR2 {sid}')")
    c = tap(f"SELECT main_id, otype, sp_type, nbref, DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',{r.ra:.7f},{r.dec:.7f}))*3600 AS sep FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{r.ra:.7f},{r.dec:.7f},0.0014))=1")
    print(sid, f'ra={r.ra:.6f} dec={r.dec:.6f}', '| by id:', a, '| cone 5":', c)
    for row in (a or c)[:1]:
        if 'main_id' in row:
            refs = tap(f"SELECT TOP 12 r.bibcode, r.\"year\", r.title FROM ref AS r JOIN has_ref AS h ON h.oidbibref=r.oidbib JOIN basic AS b ON b.oid=h.oidref WHERE b.main_id='{row['main_id']}' ORDER BY r.\"year\" DESC")
            for x in refs:
                print('    ', x.get('bibcode'), (x.get('title') or '')[:110])
