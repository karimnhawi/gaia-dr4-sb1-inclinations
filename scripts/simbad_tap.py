"""SIMBAD lookup by Gaia DR3 id and by 5 arcsec cone, via TAP (CfA mirror, then CDS)."""
import sys, requests
for a in sys.argv[1:]:
    sid, ra, dec = a.split(',')
    q = (f"SELECT b.main_id, b.otype, b.sp_type, b.nbref, DISTANCE(POINT('ICRS', b.ra, b.dec), POINT('ICRS', {ra}, {dec}))*3600 AS sep "
         f"FROM basic AS b WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra}, {dec}, 5./3600.)) = 1")
    q2 = f"SELECT b.main_id, b.otype, b.nbref FROM ident AS i JOIN basic AS b ON i.oidref = b.oid WHERE i.id = 'Gaia DR3 {sid}'"
    for host in ('simbad.cfa.harvard.edu', 'simbad.cds.unistra.fr'):
        try:
            out = []
            for qq in (q2, q):
                r = requests.get(f'https://{host}/simbad/sim-tap/sync', params={'request': 'doQuery', 'lang': 'adql', 'format': 'csv', 'query': qq}, timeout=60)
                r.raise_for_status(); out.append(r.text.strip().replace('\n', ' || '))
            print(sid, '| by id:', out[0], '| cone 5":', out[1]); break
        except Exception as e:
            print(sid, host, 'failed', str(e)[:80])
