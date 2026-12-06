"""Download and verify shared public perturbation benchmark datasets into shared/data_cache/."""

from __future__ import annotations

import shutil
import sys
import time
import urllib.request
from pathlib import Path
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h5ad_reader import get_h5ad_shape, read_h5ad_table

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "shared" / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("gene2go_all.pkl", "https://dataverse.harvard.edu/api/access/datafile/6153417"),
    ("dong_2023.h5ad", "https://exampledata.scverse.org/pertpy/dong_2023.h5ad"),
    ("kang_2018.h5ad", "https://exampledata.scverse.org/pertpy/kang_2018.h5ad"),
    ("norman_2019_raw.h5ad", "https://exampledata.scverse.org/pertpy/norman_2019_raw.h5ad"),
    ("replogle_2022_k562_essential.h5ad", "https://exampledata.scverse.org/pertpy/replogle_2022_k562_essential.h5ad"),
    ("srivatsan_2020_sciplex3.h5ad", "https://exampledata.scverse.org/pertpy/srivatsan_2020_sciplex3.h5ad"),
]


def download_file(filename: str, url: str) -> Path:
    dest = CACHE_DIR / filename
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[SKIP] {filename} already cached ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    part = CACHE_DIR / f"{filename}.part"
    t0 = time.time()
    print(f"[GET ] {filename} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (pertpy/0.9)"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_print = 0.0
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_print >= 10.0:
                pct = f"{100 * downloaded / total:.1f}%" if total else "?"
                rate = downloaded / 1e6 / max(1e-3, now - t0)
                print(f"       {filename}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}) @ {rate:.1f} MB/s", flush=True)
                last_print = now
    shutil.move(str(part), str(dest))
    dt = time.time() - t0
    print(f"[DONE] {filename}: {dest.stat().st_size / 1e6:.1f} MB in {dt:.1f}s", flush=True)
    return dest


def inspect_h5ad(path: Path) -> None:
    with h5py.File(path, "r") as f:
        shape = get_h5ad_shape(f, "X")
        obs = read_h5ad_table(f["obs"], parent=f, name="obs")
        var = read_h5ad_table(f["var"], parent=f, name="var")
        layers = list(f["layers"].keys()) if "layers" in f else []
        has_raw = "raw" in f
        raw_shape = get_h5ad_shape(f, "raw/X") if (has_raw and "X" in f["raw"]) else None
        print(f"\n=== {path.name}: shape={shape}, raw_shape={raw_shape}, layers={layers} ===", flush=True)
        print("  obs cols:", list(obs.columns), flush=True)
        print("  var cols:", list(var.columns), "var index[:5]:", list(var.index[:5]), flush=True)
        for col in obs.columns[:12]:
            vc = obs[col].astype(str).value_counts()
            print(f"    obs[{col!r}] n_unique={len(vc)}, top={dict(list(vc.items())[:4])}", flush=True)


def main() -> None:
    for fn, url in DATASETS:
        dest = download_file(fn, url)
        if fn.endswith(".h5ad"):
            inspect_h5ad(dest)


if __name__ == "__main__":
    main()
