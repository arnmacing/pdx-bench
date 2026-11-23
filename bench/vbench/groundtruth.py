"""Ground truth (exact top-100 from ClickHouse) with on-disk cache, Recall@k and eps-recall."""

import hashlib
import time

import numpy as np

from .client import vec_literal
from .schema import filter_predicate, where_clause

GT_K = 100
EPS = 1e-3


def gt_key(ds, filter_name):
    pred = filter_predicate(filter_name)
    h = hashlib.sha256(f"{ds.meta['train_sha256']}|{pred}|{ds.rows}".encode()).hexdigest()
    return h


def gt_path(ds, filter_name):
    d = ds.dir / "gt"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{filter_name}_{ds.rows}_{gt_key(ds, filter_name)[:8]}.npz"


def compute_gt(client, ds, filter_name="none", k=GT_K, max_threads=8, force=False):
    """SELECT id, dist ORDER BY dist, id LIMIT k with use_skip_indexes = 0 for every query.
    Returns (ids [Q,k] int64, dists [Q,k] float64); cached as .npz keyed by
    sha256(train.npy) + predicate + rows."""
    path = gt_path(ds, filter_name)
    key = gt_key(ds, filter_name)
    if path.exists() and not force:
        z = np.load(path)
        if str(z["key"]) == key and z["ids"].shape[1] >= k:
            return z["ids"][:, :k], z["dists"][:, :k], {"cached": True, "path": str(path)}
    queries = ds.queries
    where = where_clause(filter_name)
    ids = np.full((len(queries), k), -1, dtype=np.int64)
    dists = np.full((len(queries), k), np.inf, dtype=np.float64)
    settings = {"use_skip_indexes": 0, "max_threads": max_threads}
    t0 = time.time()
    for qi, q in enumerate(queries):
        sql = (f"SELECT id, {ds.metric}(vec, {vec_literal(q)}) AS d FROM {ds.table}{where} "
               f"ORDER BY d, id LIMIT {k}")
        rows = client.rows(sql, settings=settings)
        for j, (i, d) in enumerate(rows):
            ids[qi, j] = i
            dists[qi, j] = d
    elapsed = time.time() - t0
    np.savez(path, ids=ids, dists=dists, key=key, filter=filter_predicate(filter_name),
             rows=ds.rows, k=k, seconds=elapsed)
    print(f"[gt] {ds.id} filter={filter_name}: {len(queries)} queries x top-{k} in {elapsed:.1f} s -> {path.name}")
    return ids, dists, {"cached": False, "path": str(path), "seconds": elapsed}


# --- recall ------------------------------------------------------------------

def recall_at_k(result_ids, gt_ids, k):
    """Mean over queries of |A_k ∩ G_k| / k (ids < 0 are padding). Returns (mean, per-query)."""
    per = np.empty(len(gt_ids))
    for qi in range(len(gt_ids)):
        a = set(int(x) for x in result_ids[qi][:k] if x >= 0)
        g = set(int(x) for x in gt_ids[qi][:k])
        per[qi] = len(a & g) / k
    return float(per.mean()), per


def distances_np(train, q, ids, metric):
    """Distances recomputed in float64 numpy for the eps-recall."""
    v = np.asarray(train[ids], dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if metric == "L2Distance":
        return np.sqrt(((v - q) ** 2).sum(axis=1))
    if metric == "cosineDistance":
        return 1.0 - (v @ q) / (np.linalg.norm(v, axis=1) * np.linalg.norm(q))
    raise ValueError(metric)


def recall_eps(result_ids, gt_ids, ds, k, eps=EPS):
    """Share of returned neighbours whose float64 distance is within (1 + eps) of the k-th GT
    distance (tolerant to ties and bf16 noise). Returns (mean, per-query)."""
    train, queries = ds.train, ds.queries
    per = np.empty(len(gt_ids))
    for qi in range(len(gt_ids)):
        g = np.asarray(gt_ids[qi][:k], dtype=np.int64)
        d_k = distances_np(train, queries[qi], g, ds.metric).max()
        a = np.asarray([x for x in result_ids[qi][:k] if x >= 0], dtype=np.int64)
        if len(a) == 0:
            per[qi] = 0.0
            continue
        d_a = distances_np(train, queries[qi], a, ds.metric)
        per[qi] = (d_a <= d_k * (1 + eps) + 1e-9).sum() / k
    return float(per.mean()), per


def run_exact(client, ds, filter_name="none", k=10, settings=None, n=None):
    """Exact search through ClickHouse without the index (V1: must equal GT); first n queries."""
    base = {"use_skip_indexes": 0}
    if settings:
        base.update(settings)
    where = where_clause(filter_name)
    queries = ds.queries if n is None else ds.queries[:n]
    out = np.full((len(queries), k), -1, dtype=np.int64)
    for qi, q in enumerate(queries):
        rows = client.rows(f"SELECT id FROM {ds.table}{where} ORDER BY {ds.metric}(vec, {vec_literal(q)}) AS d, id LIMIT {k}",
                           settings=base)
        out[qi, : len(rows)] = [r[0] for r in rows]
    return out
