"""High-energy / UV / H-alpha catalogue check around positions (VizieR cone searches)."""
import sys, io, requests, warnings
warnings.filterwarnings('ignore')
from astropy.io.votable import parse_single_table
CATS = {'ROSAT 2RXS': ('IX/47/2rxs', 40), 'XMM 4XMM-DR13': ('IX/69/xmm4d13s', 15), 'XMM slew 2': ('IX/53/xmmsl2c', 30), 'Swift 2SXPS': ('IX/58/2sxps', 15),
        'Chandra CSC2': ('IX/57/csc2master', 5), 'eROSITA eRASS1': ('J/A+A/682/A34/erass1-m', 20), 'GALEX GUVcat': ('II/335/galex_ais', 5),
        'IPHAS DR2': ('II/321/iphas2', 2), 'IGAPS': ('V/165/igapsdr1', 2), 'LAMOST DR9 LRS': ('V/162/dr9', 3), 'APOGEE DR17': ('III/286/catalog', 3),
        'ASAS-SN var': ('II/366/catalog', 5), 'VSX': ('B/vsx/vsx', 5), 'Gaia DR3 var summary': ('I/358/vclassre', 2), 'ZTF periodic': ('J/ApJS/249/18/table2', 3), 'ATLAS var': ('J/AJ/156/241/table4', 3)}
KEEP = ('Name', 'name', 'Rate', 'rate', 'Flux', 'flux', 'NUV', 'FUV', 'r', 'i', 'ha', 'Ha', 'rmag', 'imag', 'hamag', 'Per', 'Type', 'Class', 'Amp', 'SpT', 'Teff', 'logg', 'RV', 'snr', 'Vmag', 'Subclass', 'Period', 'max', 'min', '_r', 'u', 'Umag', 'umag', 'g', 'gmag', 'U_RGO', 'UmagAB', 'e_NUVmag', 'NUVmag', 'FUVmag', 'HRV', 'Fe_H', 'SNR', 'VHELIO_AVG', 'VSCATTER', 'NVISITS', 'TEFF', 'LOGG', 'M_H', 'ID', 'OID')
for a in sys.argv[1:]:
    name, ra, dec = a.split(',')
    print('=' * 20, name, ra, dec)
    for label, (cat, rad) in CATS.items():
        try:
            t = None; err = None
            for host in ('vizier.cfa.harvard.edu', 'vizier.cds.unistra.fr', 'vizier.cfa.harvard.edu'):
                try:
                    r = requests.get(f'https://{host}/viz-bin/votable', params={'-source': cat, '-c': f'{ra} {dec}', '-c.rs': str(rad), '-out.max': '3', '-out.add': '_r', '-out.all': '1'}, timeout=90)
                    t = parse_single_table(io.BytesIO(r.content)).to_table(); break
                except Exception as e:
                    err = e
                    if 'No table' in str(e): break
            if t is None: raise err
            for row in t:
                d = {c: (round(float(row[c]), 4) if hasattr(row[c], 'dtype') and row[c].dtype.kind == 'f' else str(row[c])) for c in t.colnames if c in KEEP and str(row[c]) not in ('--', '', 'nan')}
                print(f'  {label} (r<{rad}"): {d}')
        except Exception as e:
            print(f'  {label}: none' if 'No table' in str(e) else f'  {label}: failed {str(e)[:60]}')
