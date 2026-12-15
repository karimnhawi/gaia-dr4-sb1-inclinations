"""Companion-mass likelihood for HESS J0632+057 with real Be-star noise.

Orbits at 317.3 d for a set of companion masses are injected into the DR4 epochs of the control Be
stars (be_vet.py: RUWE < 1.2, no DR4 binary solution), at the amplitude they would have at the
distance of HESS J0632+057, and analysed like the target (circular fit at 317.3 d). The output is how
often each mass gives an amplitude as small, as large, or as close as the one observed.
"""
import glob, os, sys, warnings
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + '/data/grb'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/grb')
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from bhsearch import io, orbit
import vet
warnings.filterwarnings('ignore')
PLX = float(os.environ.get('BE_PLX', 0.470))   # corrected parallax of the target [mas]
YEAR = 365.25
rng = np.random.default_rng(8)
target = io.epochs_by_source(pq.read_table(f'{D}/grb_epochs.parquet'))[vet.SID]
obs = vet.circ(target); A_OBS, D_OBS = obs['a0'], obs['d']
r = pd.read_csv(f'{D}/be/results.csv').set_index('source_id')
which = sys.argv[1] if len(sys.argv) > 1 else 'be'
m = (r.ruwe < 1.2) & (r.nss == 0) & (r.is_be if which == 'be' else ~r.is_be)
if which == 'quietbe': m = (r.ruwe < 1.2) & (r.nss == 0) & r.is_be & (r.chi2dof < 3)
eps = io.epochs_by_source(pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f'{D}/be/groups/*.parquet'))], promote_options='default'))
eps = [eps[s] for s in r.index[m]]
NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 40
print(f'{which}: {len(eps)} stars x {NREP} random orbits per mass; target circular a0 {A_OBS:.0f} uas, gain/scale {D_OBS:.1f}')
print('  M2   a0 injected   fitted a0 16/50/84     P(fit <= obs)  P(fit >= obs)  P(|fit - obs| < 20)   P(gain >= obs)')
for m2 in (0.0, 0.5, 1.0, 1.4, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0):
    fit, gain, ain = [], [], []
    for ep in eps:
        for _ in range(NREP):
            m1 = rng.uniform(13.2, 19.0); e = rng.uniform(0, 0.8)
            a1 = m2 * (((m1 + m2) * (vet.P0 / YEAR) ** 2) ** (1 / 3)) / (m1 + m2)
            a0 = a1 * PLX * 1e3
            inc, om, Om, T0 = vet.random_orbit(rng)
            s = replace(ep, w=ep.w + vet.orbit_signal(ep, a0, e, inc, om, Om, T0)) if m2 > 0 else ep
            c = vet.circ(s); fit.append(c['a0']); gain.append(c['d']); ain.append(a0)
            if m2 == 0: break
    fit, gain = np.array(fit), np.array(gain)
    print(f' {m2:4.1f}   {np.median(ain):6.0f}       {vet.pct(fit):>16s}        {np.mean(fit <= A_OBS):.3f}          {np.mean(fit >= A_OBS):.3f}          {np.mean(np.abs(fit - A_OBS) < 20):.3f}              {np.mean(gain >= D_OBS):.3f}')
