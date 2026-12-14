"""Escape-speed grid v_esc(R, |z|) [km/s] for the McMillan (2017) potential, saved for interpolation."""
import sys, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
from galpy.potential.mwpotentials import McMillan17
from galpy.potential import evaluatePotentials
from galpy.util.conversion import get_physical
ph = get_physical(McMillan17); ro, vo = ph['ro'], ph['vo']
phi = lambda R, z: evaluatePotentials(McMillan17, R / ro, z / ro, use_physical=False) * vo**2
R = np.geomspace(0.1, 150, 90); Z = np.concatenate([[0], np.geomspace(0.02, 150, 60)])
t0 = time.time(); inf = phi(1e5, 0.0)
G = np.array([[phi(r, z) for z in Z] for r in R])
v = np.sqrt(2 * np.clip(inf - G, 0, None))
np.savez(sys.argv[1], R=R, Z=Z, vesc=v, phi_inf=inf)
print('done', round(time.time() - t0), 's; v_esc(8.2,0)=', np.interp(8.2, R, v[:, 0]).round(1))
