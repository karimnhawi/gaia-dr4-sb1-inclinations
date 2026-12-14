"""Mirror selected Gaia DR4 bulk-repository products (VOParquet) to a local folder.

Usage: fetch_bulk.py <dest_dir> <Product/Path> [<Product/Path> ...] [--workers N]
Example product path: Non-single_stars/NssTwoBodyOrbit
Resumable: files whose size already matches the listing are skipped.
"""
import os, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

LIST = "https://gaia-dr4.eu-1.cdn77-storage.com/"
CDN = "https://cdn.gea.esac.esa.int/"
ROOT = "Gaia/gdr4/"


def _get(url, timeout=120, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # network drops are routine
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def ls(prefix):
    out, marker = [], None
    while True:
        q = {"prefix": prefix}
        if marker:
            q["marker"] = marker
        x = _get(LIST + "?" + urllib.parse.urlencode(q)).decode()
        keys = re.findall(r"<Contents>.*?<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>.*?</Contents>", x, flags=re.S)
        out += [(k, int(s)) for k, s in keys]
        if "<IsTruncated>true</IsTruncated>" in x and keys:
            m = re.search(r"<NextMarker>([^<]*)</NextMarker>", x)
            marker = m.group(1) if m else keys[-1][0]
        else:
            return out


def fetch(args):
    key, size, dest = args
    path = os.path.join(dest, key[len(ROOT):])
    if os.path.exists(path) and os.path.getsize(path) == size:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = _get(CDN + urllib.parse.quote(key), timeout=600)
    if len(data) != size:
        raise IOError(f"size mismatch {key}: {len(data)} != {size}")
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return size


def main():
    argv = sys.argv[1:]
    workers = 8
    if "--workers" in argv:
        i = argv.index("--workers")
        workers = int(argv[i + 1])
        del argv[i:i + 2]
    dest, products = argv[0], argv[1:]
    for p in products:
        files = ls(ROOT + p.strip("/") + "/")
        total = sum(s for _, s in files)
        print(f"{p}: {len(files)} files, {total/1e9:.2f} GB", flush=True)
        done = 0
        with ThreadPoolExecutor(workers) as ex:
            for n, got in enumerate(ex.map(fetch, [(k, s, dest) for k, s in files]), 1):
                done += got
                if n % 200 == 0 or n == len(files):
                    print(f"  {n}/{len(files)} files, {done/1e9:.2f} GB new", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
