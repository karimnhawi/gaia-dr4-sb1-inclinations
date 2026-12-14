"""Turn Gaia DR4 epoch tables (pyarrow) into fit-ready arrays, grouped by source."""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .orbit import Epochs, J2010_TO_REF_DAYS, bin_transits

ASTRO_COLUMNS = ["source_id", "transit_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
                 "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al",
                 "agis_source_excess_noise", "multipeak", "blended", "g_mag"]
RV_COLUMNS = ["source_id", "transit_id", "rv_validity_flag", "radial_velocity", "radial_velocity_error",
              "obs_time_rv", "rv_outlier_probability", "outlier_status", "rv_assumed_sb2", "grvs_mag"]


def _list10(col) -> np.ndarray:
    """A list<...>[10] column as an (n, 10) float array (nulls -> NaN)."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(col)
    flat = pc.list_flatten(col)
    if len(flat) == 10 * n:
        return flat.to_numpy(zero_copy_only=False).astype(float).reshape(n, 10)
    out = np.full((n, 10), np.nan)
    for i, v in enumerate(col.to_pylist()):
        if v:
            out[i, : len(v)] = [np.nan if x is None else x for x in v[:10]]
    return out


def epochs_by_source(table: pa.Table) -> dict[int, Epochs]:
    """Group an epoch_astrometry table by source and bin each transit."""
    if table.num_rows == 0:
        return {}
    sid = table["source_id"].to_numpy()
    arrs = {k: _list10(table[k]) for k in ("obs_time_tcb", "scan_pos_angle", "centroid_pos_al",
                                            "centroid_pos_error_al", "used_by_agis_al")}
    bc = table["obs_time_bary_corr"].to_numpy(zero_copy_only=False).astype(float)
    pf = table["parallax_factor_al"].to_numpy(zero_copy_only=False).astype(float)
    g = table["g_mag"].to_numpy(zero_copy_only=False).astype(float)
    mp = table["multipeak"].to_numpy(zero_copy_only=False).astype(float) if "multipeak" in table.schema.names else np.zeros(len(sid))
    bl = table["blended"].to_numpy(zero_copy_only=False).astype(float) if "blended" in table.schema.names else np.zeros(len(sid))
    out = {}
    order = np.argsort(sid, kind="stable")
    bounds = np.flatnonzero(np.diff(sid[order])) + 1
    for idx in np.split(order, bounds):
        ep = bin_transits(arrs["obs_time_tcb"][idx], bc[idx], arrs["scan_pos_angle"][idx], pf[idx],
                          arrs["centroid_pos_al"][idx], arrs["centroid_pos_error_al"][idx],
                          arrs["used_by_agis_al"][idx], g[idx])
        ep.frac_multipeak = float(np.nanmean(mp[idx]))
        ep.frac_blended = float(np.nanmean(bl[idx]))
        out[int(sid[idx[0]])] = ep
    return out


def rvs_by_source(table: pa.Table, max_outlier_prob=0.5) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Valid epoch radial velocities per source: (t [days since J2017.5], v, sigma) in km/s."""
    if table.num_rows == 0:
        return {}
    sid = table["source_id"].to_numpy()
    ok = table["rv_validity_flag"].to_numpy(zero_copy_only=False).astype(bool)
    v = table["radial_velocity"].to_numpy(zero_copy_only=False).astype(float)
    s = table["radial_velocity_error"].to_numpy(zero_copy_only=False).astype(float)
    t = table["obs_time_rv"].to_numpy(zero_copy_only=False).astype(float) - J2010_TO_REF_DAYS
    po = table["rv_outlier_probability"].to_numpy(zero_copy_only=False).astype(float)
    good = ok & np.isfinite(v) & np.isfinite(s) & (s > 0) & np.isfinite(t) & ~(po > max_outlier_prob)
    out = {}
    for s_id in np.unique(sid[good]):
        m = good & (sid == s_id)
        o = np.argsort(t[m])
        out[int(s_id)] = (t[m][o], v[m][o], s[m][o])
    return out
