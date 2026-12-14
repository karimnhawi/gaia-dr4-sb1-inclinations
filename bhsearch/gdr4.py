"""Targeted access to the Gaia DR4 bulk repository (VOParquet on a CDN).

The repository partitions source-based products into HEALPix "regions" named by a
hex base-pixel character followed by base-4 digits (DR4 documentation 18.5.3).
We read only the row groups that can contain the requested source_ids, using HTTP
range requests, so a handful of stars never costs a multi-hundred-MB download.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict

import fsspec
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LIST = "https://gaia-dr4.eu-1.cdn77-storage.com/"
CDN = "https://cdn.gea.esac.esa.int/"
ROOT = "Gaia/gdr4/"
CACHE = os.environ.get("BH_CACHE", os.path.expanduser("~/astro-bh/data/_cache"))

EPOCH_ASTROMETRY = "Golden_sample/EpochAstrometryGoldenSample"
EPOCH_RVS = "Spectroscopy/RvsEpochParametersSingle"


def _get(url, timeout=120, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def healpix_string(source_id: int) -> str:
    """Level-12 nested HEALPix tile of a source_id in the DR4 region notation."""
    idx = int(source_id) >> 35
    base = idx >> 24
    digits = [(idx >> (2 * k)) & 3 for k in range(11, -1, -1)]
    return "0123456789AB"[base] + "".join(str(d) for d in digits)


def listing(product: str) -> dict[str, list[tuple[str, int]]]:
    """region -> [(key, size)] for a product, cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "listing_" + product.replace("/", "_") + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    out, marker = defaultdict(list), None
    prefix = ROOT + product + "/data/"
    while True:
        q = {"prefix": prefix}
        if marker:
            q["marker"] = marker
        x = _get(LIST + "?" + urllib.parse.urlencode(q)).decode()
        keys = re.findall(r"<Contents>.*?<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>.*?</Contents>", x, flags=re.S)
        for k, s in keys:
            m = re.search(r"region=([0-9A-B]+)/", k)
            if m:
                out[m.group(1)].append((k, int(s)))
        if "<IsTruncated>true</IsTruncated>" in x and keys:
            m = re.search(r"<NextMarker>([^<]*)</NextMarker>", x)
            marker = m.group(1) if m else keys[-1][0]
        else:
            break
    with open(path, "w") as f:
        json.dump(out, f)
    return dict(out)


def region_of(source_id: int, regions) -> str | None:
    h = healpix_string(source_id)
    for n in range(len(h), 0, -1):
        if h[:n] in regions:
            return h[:n]
    return None


_fs = None


def _open(key):
    global _fs
    if _fs is None:
        _fs = fsspec.filesystem("https", block_size=2**20)
    return _fs.open(CDN + urllib.parse.quote(key), mode="rb", cache_type="readahead", block_size=2**20)


def fetch_sources(product: str, source_ids, columns=None, verbose=False) -> pa.Table:
    """Rows of `product` for the given source_ids, reading only matching row groups."""
    lst = listing(product)
    by_region = defaultdict(list)
    for s in source_ids:
        r = region_of(s, lst)
        if r is not None:
            by_region[r].append(int(s))
    tables = []
    for region, ids in by_region.items():
        ids = sorted(ids)
        for key, size in lst[region]:
            for attempt in range(5):
                try:
                    with _open(key) as f:
                        pf = pq.ParquetFile(f)
                        md = pf.metadata
                        col = pf.schema_arrow.names.index("source_id")
                        groups = []
                        for g in range(md.num_row_groups):
                            st = md.row_group(g).column(col).statistics
                            if st is None or not st.has_min_max or any(st.min <= s <= st.max for s in ids):
                                groups.append(g)
                        if verbose:
                            print(f"{key.split('/')[-1]}: {len(groups)}/{md.num_row_groups} row groups", flush=True)
                        if groups:
                            t = pf.read_row_groups(groups, columns=columns)
                            mask = pc.is_in(t["source_id"], value_set=pa.array(ids, type=pa.int64()))
                            t = t.filter(mask)
                            if t.num_rows:
                                tables.append(t)
                    break
                except Exception as e:  # dropped connection: retry
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
    if not tables:
        return pa.table({})
    return pa.concat_tables(tables, promote_options="default")
