"""Fetch the DR4 epoch astrometry of the two gamma-ray binaries."""
import os, sys, time
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = ROOT + '/data/grb'
os.environ.setdefault('BH_CACHE', f'{S}/cache')
sys.path.insert(0, ROOT)
import pyarrow.parquet as pq
from bhsearch import gdr4, io

IDS = [3131822364779745536, 5862299960127967488]
out = f'{S}/grb_epochs.parquet'
if not os.path.exists(out):
    t0 = time.time()
    t = gdr4.fetch_sources(gdr4.EPOCH_ASTROMETRY, IDS, columns=io.ASTRO_COLUMNS)
    print('fetched rows', t.num_rows, f'{time.time()-t0:.0f}s', flush=True)
    pq.write_table(t, out)
