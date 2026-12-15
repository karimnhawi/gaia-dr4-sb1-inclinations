"""Is the 113 d periodogram peak of HESS J0632+057 compatible with being an alias of a 317.3 d orbit?"""
import sys, warnings
from dataclasses import replace
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pyarrow.parquet as pq
from bhsearch import io, orbit
warnings.filterwarnings('ignore')
ep = io.epochs_by_source(pq.read_table(ROOT + '/data/grb/grb_epochs.parquet'))[3131822364779745536]
rng = np.random.default_rng(21)
PA = np.arange(100, 126.1, 1.0)      # alias window
PM = np.arange(300, 330.1, 1.0)      # main window
base = orbit._base_design(ep)


def gains(e_):
    _, c5, _ = orbit.fit_single(e_)
    ca, cm = orbit.circular_periodogram(e_, PA), orbit.circular_periodogram(e_, PM)
    c317 = orbit.circular_periodogram(e_, np.array([317.3]))[0]
    return c5 - ca.min(), c5 - cm.min(), c5 - c317, PA[ca.argmin()]


obs = gains(ep)
print(f'observed: best gain 100-126 d {obs[0]:.1f} (at {obs[3]:.0f} d); best 300-330 d {obs[1]:.1f}; at 317.3 d {obs[2]:.1f}; ratio alias/main {obs[0]/obs[1]:.2f}')
for lab, Ptrue in (('true signal at 317.3 d', 317.3), ('true signal at 113 d', 113.0)):
    od = orbit._orbit_design(ep, Ptrue, 0.0, 0.0)
    Dm = np.hstack([base, od]); b9, _, _ = orbit._wls(Dm, ep.w, ep.sig)
    z = (ep.w - Dm @ b9) / ep.sig * np.sqrt(len(ep) / (len(ep) - 9))
    sim = np.array([gains(replace(ep, w=Dm @ b9 + rng.choice(z, len(ep)) * ep.sig))[:3] for _ in range(2000)])
    r = sim[:, 0] / sim[:, 1]
    print(f'[{lab}] simulated gain 100-126 d: {np.percentile(sim[:,0],[5,50,95]).round(0)}; 300-330 d: {np.percentile(sim[:,1],[5,50,95]).round(0)}; ratio alias/main 5/50/95: {np.percentile(r,[5,50,95]).round(2)}')
    print(f'    P(short-period peak >= long-period peak) = {np.mean(r>=1):.3f}; P(ratio >= observed {obs[0]/obs[1]:.2f}) = {np.mean(r>=obs[0]/obs[1]):.3f}; P(ratio <= observed) = {np.mean(r<=obs[0]/obs[1]):.3f}')
    print(f'    P(both peaks >= observed minimum {min(obs[0],obs[1]):.0f}) = {np.mean((sim[:,0]>=min(obs[:2]))&(sim[:,1]>=min(obs[:2]))):.3f}')
