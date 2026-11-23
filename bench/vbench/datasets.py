"""Download datasets, convert to train.npy / queries.npy (float32), keep meta.json.

Layout: <datasets>/<id>/{source file, train.npy, queries.npy, neighbors.npy, meta.json, gt/}.
`rows` limits train to the first N rows (local subsets); the full 1M loads happen on the server.
"""

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from .config import ConfigError, sha256_file

HF_API = "https://huggingface.co/api/datasets/{repo}/tree/main/data"
HF_FILE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
USER_AGENT = "vbench/0.1 (vector search benchmark)"


def download(url, dest, expected_sha256=None):
    dest = Path(dest)
    if dest.exists():
        print(f"[data] exists: {dest}")
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"[data] downloading {url} -> {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            done = 0
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
        tmp.rename(dest)
        print(f"[data] downloaded {done / 2**20:.1f} MiB in {time.time() - t0:.0f} s")
    actual = sha256_file(dest)
    if expected_sha256 and actual != expected_sha256:
        raise ConfigError(f"sha256 mismatch for {dest}: {actual} != {expected_sha256}")
    if not expected_sha256:
        print(f"[data] sha256 of {dest.name} not pinned in datasets.yaml, actual = {actual}")
    return actual


def _link_from_cache(machine, spec, dest):
    """Use an already downloaded copy (machine.dataset_cache) instead of downloading."""
    cached = machine.dataset_cache.get(spec["id"])
    if cached and Path(cached).exists() and not dest.exists():
        os.symlink(cached, dest)
        print(f"[data] symlink {dest} -> {cached}")


def prepare_hdf5(machine, spec, rows=None):
    import h5py

    ddir = machine.dataset_dir(spec["id"])
    ddir.mkdir(parents=True, exist_ok=True)
    src = ddir / spec["file"]
    _link_from_cache(machine, spec, src)
    src_sha = download(spec["url"], src, spec.get("sha256"))
    nq = int(spec["queries"])
    with h5py.File(src, "r") as h5:
        total = h5["train"].shape[0]
        n = total if rows is None else min(int(rows), total)
        t0 = time.time()
        train = np.asarray(h5["train"][:n], dtype=np.float32)
        queries = np.asarray(h5["test"][:nq], dtype=np.float32)
        neighbors = np.asarray(h5["neighbors"][:nq], dtype=np.int64)
        distances = np.asarray(h5["distances"][:nq], dtype=np.float64)
    np.save(ddir / "train.npy", train)
    np.save(ddir / "queries.npy", queries)
    np.save(ddir / "neighbors.npy", neighbors)
    np.save(ddir / "distances.npy", distances)
    meta = {
        "id": spec["id"], "source": str(src), "source_sha256": src_sha,
        "rows": int(n), "rows_total_in_source": int(total), "dims": int(train.shape[1]),
        "queries": int(nq), "metric": spec["metric"],
        "neighbors_valid": bool(n == total),  # hdf5 neighbors refer to the full train set
        "train_sha256": sha256_file(ddir / "train.npy"),
        "queries_sha256": sha256_file(ddir / "queries.npy"),
        "prepared_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "convert_seconds": round(time.time() - t0, 1),
    }
    return _finish(ddir, meta, train)


def hf_list_parquet(repo):
    req = urllib.request.Request(HF_API.format(repo=repo), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        entries = json.load(r)
    paths = sorted(e["path"] for e in entries if e.get("path", "").endswith(".parquet"))
    if not paths:
        raise ConfigError(f"no parquet files listed for {repo}")
    return paths


def prepare_hf_parquet(machine, spec, rows=None):
    """OpenAI-1536 (KShivendu/dbpedia-entities-openai-1M): first `files` parquet files,
    last `queries` rows are held out as queries. NOT tested locally (lab server only)."""
    import pyarrow.parquet as pq

    ddir = machine.dataset_dir(spec["id"])
    (ddir / "parquet").mkdir(parents=True, exist_ok=True)
    paths = hf_list_parquet(spec["repo"])[: int(spec["files"])]
    files = []
    for p in paths:
        dest = ddir / "parquet" / Path(p).name
        files.append((dest, download(HF_FILE.format(repo=spec["repo"], path=p), dest)))
    col = spec["column"]
    dims = int(spec["dims"])
    total = sum(pq.ParquetFile(f).metadata.num_rows for f, _ in files)
    nq = int(spec["queries"])
    n_all = total if rows is None else min(int(rows) + nq, total)
    n_train = n_all - nq
    t0 = time.time()
    train = np.lib.format.open_memmap(ddir / "train.npy", mode="w+", dtype=np.float32, shape=(n_train, dims))
    queries = np.empty((nq, dims), dtype=np.float32)
    pos = 0
    for f, _ in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16384, columns=[col]):
            block = np.asarray(batch.column(0).to_pylist(), dtype=np.float32)
            if block.shape[1] != dims:
                raise ConfigError(f"{f}: dims {block.shape[1]} != {dims}")
            for row in block:
                if pos >= n_all:
                    break
                if pos < n_train:
                    train[pos] = row
                else:
                    queries[pos - n_train] = row
                pos += 1
    if pos != n_all:
        raise ConfigError(f"read {pos} rows, expected {n_all}")
    train.flush()
    del train
    np.save(ddir / "queries.npy", queries)
    meta = {
        "id": spec["id"], "source": [str(f) for f, _ in files], "source_sha256": [s for _, s in files],
        "rows": int(n_train), "rows_total_in_source": int(total), "dims": dims, "queries": nq,
        "metric": spec["metric"], "neighbors_valid": False, "holdout": "last rows of the loaded files",
        "train_sha256": sha256_file(ddir / "train.npy"), "queries_sha256": sha256_file(ddir / "queries.npy"),
        "prepared_at": time.strftime("%Y-%m-%d %H:%M:%S"), "convert_seconds": round(time.time() - t0, 1),
    }
    return _finish(ddir, meta, np.load(ddir / "train.npy", mmap_mode="r"))


def _finish(ddir, meta, train):
    meta["train_bytes"] = int(train.shape[0]) * int(train.shape[1]) * 4
    with open(ddir / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[data] {meta['id']}: train {train.shape}, queries {meta['queries']}, "
          f"train.npy sha256 {meta['train_sha256'][:12]}..., {meta['convert_seconds']} s")
    return meta


def prepare(machine, spec, rows=None):
    if spec["source"] == "hdf5":
        return prepare_hdf5(machine, spec, rows)
    if spec["source"] == "hf_parquet":
        return prepare_hf_parquet(machine, spec, rows)
    raise ConfigError(f"unknown dataset source {spec['source']}")


class Dataset:
    """Prepared dataset on disk (lazy numpy arrays)."""

    def __init__(self, machine, spec):
        self.machine = machine
        self.spec = spec
        self.id = spec["id"]
        self.dir = machine.dataset_dir(self.id)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise ConfigError(f"dataset {self.id} not prepared: run `vbench prepare-data {self.id}`")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.rows = self.meta["rows"]
        self.dims = self.meta["dims"]
        self.metric = self.meta["metric"]
        self.table = spec["table"]
        self._train = None
        self._queries = None

    @property
    def train(self):
        if self._train is None:
            self._train = np.load(self.dir / "train.npy", mmap_mode="r")
        return self._train

    @property
    def queries(self):
        if self._queries is None:
            self._queries = np.load(self.dir / "queries.npy")
        return self._queries

    @property
    def neighbors(self):
        p = self.dir / "neighbors.npy"
        return np.load(p) if p.exists() and self.meta.get("neighbors_valid") else None

    @property
    def train_path(self):
        return self.dir / "train.npy"
