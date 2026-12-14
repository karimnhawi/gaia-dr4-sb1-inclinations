"""Broadband photometry collector for the SED companion test (used by sedfit.py).

Queries VizieR (CfA mirror first, CDS as fallback) by position only and returns a
list of photometric points with catalogue errors, quality flags and the reason a
point was dropped. Results are cached as JSON so reruns do not hit the network.

Bands and the model filter each one is compared with (MIST BC tables):
  Gaia DR3 G/BP/RP          -> Gaia_*_EDR3 (Vega)
  APASS9 B, V               -> Bessell_B/V (Vega)       (Johnson vs Bessell: extra 0.03 mag)
  APASS9 g', r', i'         -> SDSS_g/r/i (AB)          (APASS vs SDSS2.5m: extra 0.03 mag)
  Pan-STARRS1 grizy (mean)  -> PS_* (AB)
  IGAPS DR1 rI, i, Halpha   -> INT_IPHAS_gR/gI/Ha (Vega); IPHAS DR2 as fallback
  2MASS J H Ks              -> 2MASS_* (Vega)
  AllWISE W1 W2 (W3 W4)     -> WISE_* (Vega); W3/W4 only used to flag infrared excess
  GALEX AIS NUV             -> GALEX_NUV (AB)
  SDSS DR16 u               -> SDSS_u (AB)
IGAPS U_RGO and g have no MIST filter: they are recorded but not fitted.
"""
import io, json, os, time
import numpy as np
import requests
from astropy.io.votable import parse_single_table

HOSTS = ('vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr')
# saturation-safe bright limits (mag); points brighter than this are dropped
PS1_BRIGHT = {'g': 14.0, 'r': 14.0, 'i': 14.0, 'z': 13.5, 'y': 12.5}
IGAPS_BRIGHT = 12.5
WISE_SAT = {'W1': 8.0, 'W2': 6.7}  # brighter: partially saturated, profile-fit with extra error


def _query(cat, ra, dec, rad=2.0):
    last = None
    for host in HOSTS:
        for attempt in range(2):
            try:
                r = requests.get(f'https://{host}/viz-bin/votable',
                                 params={'-source': cat, '-c': f'{ra} {dec}', '-c.rs': str(rad),
                                         '-out.max': '5', '-out.all': '1', '-out.add': '_r', '-sort': '_r'},
                                 timeout=90)
                if r.status_code != 200:
                    raise RuntimeError(f'HTTP {r.status_code}')
                try:
                    t = parse_single_table(io.BytesIO(r.content)).to_table()
                except Exception as e:
                    if b'<TABLE' not in r.content:
                        return []  # no rows within radius
                    raise
                rows = []
                for row in t:
                    d = {}
                    for c in t.colnames:
                        v = row[c]
                        if np.ma.is_masked(v):
                            continue
                        v = v.item() if hasattr(v, 'item') else v
                        if isinstance(v, bytes):
                            v = v.decode()
                        if isinstance(v, float) and not np.isfinite(v):
                            continue
                        d[c] = v
                    rows.append(d)
                rows.sort(key=lambda d: d.get('_r', 99))
                return rows
            except Exception as e:
                last = f'{host}: {e}'
                time.sleep(2)
    raise RuntimeError(f'{cat} failed: {last}')


def _pt(survey, band, model, mag, err, kind, use=True, why='', **extra):
    d = dict(survey=survey, band=band, model=model, mag=float(mag),
             err=(float(err) if err is not None and np.isfinite(err) else None),
             epoch_kind=kind, use=bool(use), why=why)
    d.update(extra)
    return d


def collect(source_id, ra, dec, cache_dir=None, refresh=False):
    """Return dict(points=[...], raw={cat: row}, log=[...])."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        fn = os.path.join(cache_dir, f'phot_{source_id}.json')
        if os.path.exists(fn) and not refresh:
            return json.load(open(fn))
    pts, raw, log = [], {}, []

    def get(cat, rad=2.0):
        try:
            rows = _query(cat, ra, dec, rad)
        except Exception as e:
            log.append(f'{cat}: query failed ({str(e)[:120]})')
            return None
        if not rows:
            log.append(f'{cat}: no source within {rad}"')
            return None
        raw[cat] = rows[0]
        if len(rows) > 1:
            log.append(f'{cat}: {len(rows)} rows within {rad}", nearest taken (r={rows[0].get("_r")})')
        return rows[0]

    # Gaia DR3 (match by source_id)
    try:
        rows = _query('I/355/gaiadr3', ra, dec, 3.0)
        rows = [r for r in rows if int(r.get('Source', -1)) == int(source_id)]
    except Exception as e:
        rows = []
        log.append(f'Gaia DR3 query failed: {e}')
    if rows:
        g = rows[0]
        raw['I/355/gaiadr3'] = g
        for b in ('G', 'BP', 'RP'):
            if f'{b}mag' in g:
                pts.append(_pt('Gaia', b, f'Gaia_{b}_EDR3', g[f'{b}mag'], g.get(f'e_{b}mag'), 'mean',
                               n_obs=g.get(f'o_{b}mag')))
    else:
        log.append('Gaia DR3 source_id not found by position')

    a = get('II/336/apass9')
    if a:
        for col, band, model, kind in (('Bmag', 'B', 'Bessell_B', 'johnson'), ('Vmag', 'V', 'Bessell_V', 'johnson'),
                                       ('g_mag', "g'", 'SDSS_g', 'sloan'), ('r_mag', "r'", 'SDSS_r', 'sloan'),
                                       ('i_mag', "i'", 'SDSS_i', 'sloan')):
            if col in a:
                e = a.get('e_' + col)
                why = ''
                if e is None or e <= 0:
                    e = 0.10
                    why = 'APASS error 0 (single night): set 0.10'
                pts.append(_pt('APASS9', band, model, a[col], e, 'single', why=why, filter_mismatch=0.03,
                               nobs=a.get('nobs')))

    p = get('II/349/ps1')
    if p:
        for b in 'grizy':
            m, e, n = p.get(f'{b}mag'), p.get(f'e_{b}mag'), p.get(f'o_{b}mag', 0)
            if m is None:
                continue
            use, why = True, ''
            if e is None or not n or n < 2:
                use, why = False, f'no mean PSF error / {n} detections (saturated or stack-only)'
            elif m < PS1_BRIGHT[b]:
                use, why = False, f'brighter than PS1 saturation limit {PS1_BRIGHT[b]}'
            pts.append(_pt('PS1', b, f'PS_{b}', m, e, 'mean', use=use, why=why, n_obs=n))

    ig = get('V/165/igapsdr1')
    if ig:
        for col, band, model, sat in (('rImag', 'r_I', 'INT_IPHAS_gR', 'SaturatedrI'), ('imag', 'i', 'INT_IPHAS_gI', 'Saturatedi'),
                                      ('Hamag', 'Ha', 'INT_IPHAS_Ha', 'SaturatedHa')):
            if col in ig:
                use, why = True, ''
                if ig.get(sat) not in (None, 0, False, '0', 'false', 'False', 'F'):
                    use, why = False, 'flagged saturated'
                elif ig[col] < IGAPS_BRIGHT:
                    use, why = False, f'brighter than {IGAPS_BRIGHT} (saturation risk)'
                pts.append(_pt('IGAPS', band, model, ig[col], ig.get('e_' + col), 'single', use=use, why=why))
        for col in ('Umag', 'gmag'):
            if col in ig:
                pts.append(_pt('IGAPS', col[0] + ('_RGO' if col == 'Umag' else ''), None, ig[col], ig.get('e_' + col),
                               'single', use=False, why='no MIST filter for this band: recorded only'))
    else:
        ip = get('II/321/iphas2')
        if ip:
            for col, band, model, sat in (('r', 'r_I', 'INT_IPHAS_gR', 'rSaturated'), ('i', 'i', 'INT_IPHAS_gI', 'iSaturated'),
                                          ('ha', 'Ha', 'INT_IPHAS_Ha', 'haSaturated')):
                if col in ip:
                    use, why = True, ''
                    if ip.get(sat) not in (None, 0, False, '0', 'false', 'False', 'F'):
                        use, why = False, 'flagged saturated'
                    elif ip[col] < IGAPS_BRIGHT:
                        use, why = False, f'brighter than {IGAPS_BRIGHT} (saturation risk)'
                    pts.append(_pt('IPHAS2', band, model, ip[col], ip.get(col + 'Err'), 'single', use=use, why=why))

    t = get('II/246/out')
    if t:
        q = t.get('Qflg', 'UUU')
        for i, b in enumerate(('J', 'H', 'K')):
            if f'{b}mag' in t:
                ok = q[i] in 'ABC'
                pts.append(_pt('2MASS', b if b != 'K' else 'Ks', f'2MASS_{b if b != "K" else "Ks"}', t[f'{b}mag'],
                               t.get(f'e_{b}mag'), 'single', use=ok, why='' if ok else f'Qflg {q[i]}'))

    w = get('II/328/allwise')
    if w:
        ccf, qph = w.get('ccf', '0000'), w.get('qph', 'AAAA')
        for i, b in enumerate(('W1', 'W2', 'W3', 'W4')):
            if f'{b}mag' not in w:
                continue
            ok = ccf[i] == '0' and qph[i] in 'AB'
            why = '' if ok else f'ccf {ccf[i]} qph {qph[i]}'
            extra_err = 0.0
            if b in WISE_SAT and w[f'{b}mag'] < WISE_SAT[b]:
                extra_err = 0.05
                why = (why + '; ' if why else '') + 'partially saturated: +0.05 mag'
            pts.append(_pt('AllWISE', b, f'WISE_{b}', w[f'{b}mag'], w.get(f'e_{b}mag'), 'mean',
                           use=ok and b in ('W1', 'W2'), why=why if b in ('W1', 'W2') else 'IR-excess check only',
                           filter_mismatch=extra_err, excess_only=b in ('W3', 'W4')))

    gx = get('II/335/galex_ais', 3.0)
    if gx and 'NUVmag' in gx:
        pts.append(_pt('GALEX', 'NUV', 'GALEX_NUV', gx['NUVmag'], gx.get('e_NUVmag'), 'single'))
    elif gx is None:
        log.append('GALEX AIS: no NUV source within 3" (no upper limit used: tile coverage not checked)')

    s = get('V/154/sdss16')
    if s and 'upmag' in s:
        pts.append(_pt('SDSS', 'u', 'SDSS_u', s['upmag'], s.get('e_upmag'), 'single'))

    out = dict(source_id=int(source_id), ra=ra, dec=dec, points=pts, raw=raw, log=log)
    if cache_dir:
        json.dump(out, open(fn, 'w'), indent=1, default=str)
    return out


if __name__ == '__main__':
    import sys
    r = collect(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    for p in r['points']:
        print(p)
    print('\n'.join(r['log']))
