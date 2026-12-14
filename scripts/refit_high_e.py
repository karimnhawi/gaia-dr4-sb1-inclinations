"""Refit the sources whose stored fits may be corrupted by the old kepler_E.

The Newton solver used until 2026-12-14 did not converge for some orbital phases once e > ~0.91.
This reruns fit_sweep.do_source (same code, same settings) for:
  - every source with an anchored row (fits/anch_*.parquet) at eccentricity > --emin-anch;
  - every source whose blind full fit (fits/fit_*.parquet) ended at e > --emin-blind;
  - a random control sample of low-e sources, which must reproduce exactly.

Modes:
  refit_high_e.py fit   DATA OUT [--workers N]   write replacement rows to OUT/{fit,anch}_<region>.parquet
  refit_high_e.py merge DATA OUT                 back up the touched DATA/fits files to DATA/fits_pre_kfix/
                                                 and patch the replacement rows into DATA/fits in place
"""
import argparse, glob, importlib.util, json, os, shutil, sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['fit', 'merge'])
ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--emin-anch', type=float, default=0.9)
ap.add_argument('--emin-blind', type=float, default=0.85)
ap.add_argument('--n-control', type=int, default=300)
args = ap.parse_args()
FITS = os.path.join(args.data, 'fits')
os.makedirs(args.out, exist_ok=True)


def region_of(path, prefix):
    return os.path.basename(path)[len(prefix):-len('.parquet')]


def select():
    """region -> set of source_ids to refit, plus the control ids."""
    todo, control = {}, set()
    rng = np.random.default_rng(1)
    lo_a, lo_b = [], []
    for f in glob.glob(os.path.join(FITS, 'anch_*.parquet')):
        d = pd.read_parquet(f, columns=['source_id', 'eccentricity'])
        r = region_of(f, 'anch_')
        todo.setdefault(r, set()).update(d.source_id[d.eccentricity > args.emin_anch].astype('int64'))
        lo_a += [(r, int(s)) for s in d.source_id[d.eccentricity < 0.5]]
    for f in glob.glob(os.path.join(FITS, 'fit_*.parquet')):
        d = pd.read_parquet(f)
        if 'e' not in d.columns:
            continue
        d = d[['source_id', 'e']]
        r = region_of(f, 'fit_')
        todo.setdefault(r, set()).update(d.source_id[d.e > args.emin_blind].astype('int64'))
        lo_b += [(r, int(s)) for s in d.source_id[d.e < 0.5]]
    for pool in (lo_a, lo_b):
        for i in rng.choice(len(pool), size=min(args.n_control, len(pool)), replace=False):
            r, s = pool[i]
            todo.setdefault(r, set()).add(s); control.add(s)
    return {r: s for r, s in todo.items() if s}, control


def load_fit_sweep():
    """Import scripts/fit_sweep.py as a module with the settings of the original sweep."""
    here = os.path.dirname(os.path.abspath(__file__))
    argv = sys.argv
    sys.argv = [os.path.join(here, 'fit_sweep.py'), os.path.join(args.data, 'epochs_astro'), os.path.join(args.out, '_unused'),
                '--nss', os.path.join(args.data, 'derived_nss_orbits.parquet')]
    spec = importlib.util.spec_from_file_location('fit_sweep', sys.argv[0])
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


FS = None
EXPECTED = None


def refit_region(job):
    region, sids = job
    outf, outa = os.path.join(args.out, f'fit_{region}.parquet'), os.path.join(args.out, f'anch_{region}.parquet')
    if os.path.exists(outf):
        return region, 0, 0.0
    t0 = time.time()
    epochs = os.path.join(args.data, 'epochs_astro')
    files = [os.path.join(epochs, n) for n in EXPECTED[region] if os.path.exists(os.path.join(epochs, n))]
    t = pa.concat_tables([pq.read_table(f, filters=[('source_id', 'in', sorted(sids))]) for f in files]).to_pandas()
    Epochs = FS.Epochs
    rows, anch = [], []
    # identical to fit_sweep.do_region, restricted to the selected sources
    for sid, g in t.groupby('source_id', sort=False):
        if len(g) < 25:
            continue
        g = g.sort_values('t')
        ep = Epochs(g.t.values, g.w.values, g.sig.values.astype(float), g.theta.values.astype(float), g.f.values.astype(float), g.n_ccd.values,
                    g_mag=float(np.nanmedian(g.g_mag.values)), n_transits_raw=len(g))
        ep.excess_noise = float(g.excess_noise.values[0]); ep.frac_multipeak = float(g.multipeak.mean()); ep.frac_blended = float(g.blended.mean())
        try:
            r, an = FS.do_source(int(sid), ep, FS.spec_rows_for(int(sid)))
        except Exception as ex:
            r, an = [dict(source_id=int(sid), n=len(ep), fit_error=repr(ex)[:200])], []
        rows += r; anch += an
    pd.DataFrame(anch).to_parquet(outa + '.tmp'); os.replace(outa + '.tmp', outa)
    pd.DataFrame(rows).to_parquet(outf + '.tmp'); os.replace(outf + '.tmp', outf)
    return region, len(rows), time.time() - t0


def do_fit():
    global FS, EXPECTED
    todo, control = select()
    n = sum(len(s) for s in todo.values())
    json.dump({'control': sorted(int(x) for x in control), 'n_sources': n, 'n_regions': len(todo),
               'emin_anch': args.emin_anch, 'emin_blind': args.emin_blind}, open(os.path.join(args.out, 'selection.json'), 'w'))
    print(f'{n} sources in {len(todo)} regions ({len(control)} controls)', flush=True)
    FS = load_fit_sweep()
    EXPECTED = {r: [k.split('/')[-1] for k, _ in v] for r, v in FS.gdr4.listing(FS.gdr4.EPOCH_ASTROMETRY).items()}
    FS.nss_spec()
    jobs = sorted(todo.items(), key=lambda x: -len(x[1]))
    t0 = time.time(); done = 0
    with Pool(args.workers) as pool:
        for region, nr, dt in pool.imap_unordered(refit_region, jobs):
            done += nr
            print(f'{region}: {nr} refit in {dt:.0f}s | total {done}/{n} in {(time.time() - t0) / 60:.1f} min', flush=True)
    print('FIT_DONE', flush=True)


def do_merge():
    bak = os.path.join(args.data, 'fits_pre_kfix')
    os.makedirs(bak, exist_ok=True)
    nrep = {'fit': 0, 'anch': 0}
    for kind in ('fit', 'anch'):
        for f in sorted(glob.glob(os.path.join(args.out, f'{kind}_*.parquet'))):
            new = pd.read_parquet(f)
            ids = set(pd.read_parquet(os.path.join(args.out, 'fit_' + region_of(f, kind + '_') + '.parquet'), columns=['source_id']).source_id)
            orig = os.path.join(FITS, os.path.basename(f))
            if not os.path.exists(orig):
                if len(new):
                    raise SystemExit(f'missing original {orig}')
                continue
            saved = os.path.join(bak, os.path.basename(f))
            if not os.path.exists(saved):
                shutil.copy2(orig, saved)
            old = pd.read_parquet(saved)
            # every refit source replaces all of its rows (do_source regenerates blind and anchored rows together)
            merged = pd.concat([old[~old.source_id.isin(ids)], new], ignore_index=True)
            merged.to_parquet(orig + '.tmp'); os.replace(orig + '.tmp', orig)
            nrep[kind] += len(new)
    print('merged', nrep, '| originals in', bak, flush=True)


if __name__ == '__main__':
    do_fit() if args.mode == 'fit' else do_merge()
