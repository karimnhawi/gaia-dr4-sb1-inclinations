import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, __file__.rsplit('/scripts', 1)[0])
from bhsearch import io, orbit
D = 'data'
eps = io.epochs_by_source(pq.read_table(f'{D}/_cache/validate_epochs.parquet'))
n = pq.read_table(f'{D}/derived_nss_orbits.parquet').to_pandas()
n = n[n.source_id.isin(list(eps))]
for _, r in n.iterrows():
    ep = eps[int(r.source_id)]
    free = orbit.fit_orbit(ep)
    a = orbit.fit_anchored(ep, r.period, r.eccentricity, r.t_periastron)
    K = r.semi_amplitude_primary
    a1sini = 9.1913e-5 * K * r.period * np.sqrt(1 - r.eccentricity**2) if np.isfinite(K) else np.nan
    ratio = a['a0'] * np.sin(np.radians(a['inc'])) / (a['parallax'] * a1sini)
    print(f"{r.source_id} {r.solution_type:16s} P={r.period:8.2f} e={r.eccentricity:.2f} | anchored chi2={a['chi2_orbit']:9.1f} free chi2(noscale)={free.extra.get('chi2_full', np.nan):9.1f} n={a['n']} "
          f"| a0 pub={r.semi_major_axis:.3f} anch={a['a0']:.3f} | inc pub={r.inclination:.1f} anch={a['inc']:.1f} | omega pub={r.arg_periastron:.1f} anch={a['omega']:.1f} "
          f"| T0 pub mod P={r.t_periastron % r.period:.1f} free={free.T0 % free.P:.1f} | K={K:.1f} a0sini/(plx*a1sini)={ratio:.2f} dchi2={a['dchi2']:.0f}")
