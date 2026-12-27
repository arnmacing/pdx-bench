"""Tables, loading from .npy, verification, and index ADD / MATERIALIZE / DROP with timing."""

import json
import time
from pathlib import Path

import numpy as np

from .config import ConfigError

FILTERS = {
    "none": "",
    "sel50": "category < 50",
    "sel10": "category < 10",
    "sel1": "category = 7",
    "pk10": "id < 100000",
    "pk1": "id < 10000",
}

INDEX_NAME = "idx_vec"


def filter_predicate(name):
    if name not in FILTERS:
        raise ConfigError(f"unknown filter '{name}' (have: {', '.join(FILTERS)})")
    return FILTERS[name]


def where_clause(filter_name):
    pred = filter_predicate(filter_name)
    return f" WHERE {pred}" if pred else ""


# --- loading -----------------------------------------------------------------

def load_table(client, ds, drop_existing=False):
    """train.npy -> <table>_raw (FORMAT Npy, Log engine keeps insertion order)
    -> <table>(id, category, vec) with single-threaded SELECT so that id == row index."""
    table, raw = ds.table, ds.table + "_raw"
    if drop_existing:
        client.command(f"DROP TABLE IF EXISTS {table}")
    client.command(f"DROP TABLE IF EXISTS {raw}")
    client.command(f"CREATE TABLE {raw} (vec Array(Float32)) ENGINE = Log")
    # Per-dataset MergeTree settings (datasets.yaml `table_settings`): with 1536-d rows (6 KiB each) the
    # default index_granularity_bytes = 10 MiB cuts marks at ~2048 rows, so the index granule of
    # GRANULARITY 16 would hold 32k instead of 131k vectors (C10 finding); openai500k sets it to 1 GiB.
    extra = "".join(f", {k} = {v}" for k, v in (ds.spec.get("table_settings") or {}).items())
    client.command(
        f"CREATE TABLE {table} (id UInt32, category UInt8, vec Array(Float32)) "
        f"ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 8192{extra}"
    )
    timings = {}
    t0 = time.time()
    client.run_client(f"INSERT INTO {raw} FORMAT Npy", stdin_path=ds.train_path, timeout=3600)
    timings["insert_raw_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    client.command(
        f"INSERT INTO {table} SELECT toUInt32(rowNumberInAllBlocks()) AS id, "
        f"toUInt8(cityHash64(id) % 100) AS category, vec FROM {raw} "
        f"SETTINGS max_threads = 1, max_insert_threads = 1"
    )
    timings["insert_table_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    client.command(f"OPTIMIZE TABLE {table} FINAL")
    timings["optimize_s"] = round(time.time() - t0, 2)
    client.command(f"DROP TABLE {raw}")
    print(f"[schema] loaded {table}: {timings}")
    return timings


def verify_table(client, ds, sample=20, seed=0):
    """count == rows; vectors bit-exact by id; category roughly uniform; one part."""
    table = ds.table
    count = client.scalar(f"SELECT count() FROM {table}")
    if count != ds.rows:
        raise ConfigError(f"{table}: count() = {count}, expected {ds.rows}")
    rng = np.random.default_rng(seed)
    ids = sorted(set([0, ds.rows - 1, min(12345, ds.rows - 1)] + rng.integers(0, ds.rows, sample).tolist()))
    rows = client.rows(f"SELECT id, vec FROM {table} WHERE id IN ({','.join(map(str, ids))}) ORDER BY id")
    got = {r[0]: np.asarray(r[1], dtype=np.float32) for r in rows}
    for i in ids:
        if i not in got or not np.array_equal(got[i], ds.train[i]):
            raise ConfigError(f"{table}: vec for id {i} differs from train[{i}] (or missing)")
    hist = client.rows(f"SELECT category, count() FROM {table} GROUP BY category ORDER BY category")
    counts = np.array([c for _, c in hist])
    expected = ds.rows / 100
    if len(hist) != 100 or counts.min() < 0.9 * expected or counts.max() > 1.1 * expected:
        raise ConfigError(f"{table}: category not uniform: {len(hist)} values, min {counts.min()}, max {counts.max()}")
    parts = client.scalar(f"SELECT count() FROM system.parts WHERE table = '{table}' AND active")
    print(f"[schema] verified {table}: count {count}, {len(ids)} vectors bit-exact, "
          f"category min/max {counts.min()}/{counts.max()} (expected {expected:.0f}), parts {parts}")
    return {"count": count, "checked_ids": ids, "category_min": int(counts.min()),
            "category_max": int(counts.max()), "parts": parts}


def selectivity(client, ds, filter_name):
    """Measured fraction of rows passing the filter (V10 compares it with the nominal value)."""
    return client.scalar(f"SELECT count() FROM {ds.table}{where_clause(filter_name)}") / ds.rows


# --- indexes -----------------------------------------------------------------

def index_expression(method, metric, dims, params):
    """DDL expression for `vector_similarity(...)` of a method (see configs/*.yaml)."""
    if method == "hnsw":
        q = params.get("quantization", "f32")
        return (f"vector_similarity('hnsw', '{metric}', {dims}, '{q}', "
                f"{params.get('m', 32)}, {params.get('ef_construction', 128)})")
    if method == "pdx_s2":
        # S2 prototype: brute-force PDX, exactly 3 arguments, no n_probe
        return f"vector_similarity('pdx', '{metric}', {dims})"
    if method in ("pdx", "pdx_scalar"):
        # cwida IVF: 3 arguments, or 4 with the default number of probed clusters
        # (query setting vector_search_pdx_n_probe overrides it; 0 = DDL/auto).
        # pdx_scalar is the same index queried with vector_search_pdx_kernels = 'scalar'.
        if params.get("n_probe") is not None:
            return f"vector_similarity('pdx', '{metric}', {dims}, {int(params['n_probe'])})"
        return f"vector_similarity('pdx', '{metric}', {dims})"
    if method == "pdx_bond":
        return f"vector_similarity('pdx_bond', '{metric}', {dims})"
    raise ConfigError(f"no index DDL for method '{method}'")


def add_index(client, ds, method, params, granularity, out_json=None, build_via_insert=False):
    """ALTER TABLE ADD INDEX + MATERIALIZE INDEX (mutations_sync = 2) with wall-clock
    and system.part_log timings; sizes from system.data_skipping_indices -> index.json."""
    table = ds.table
    expr = index_expression(method, ds.metric, ds.dims, params)
    ddl = f"ALTER TABLE {table} ADD INDEX {INDEX_NAME} vec TYPE {expr} GRANULARITY {granularity}"
    if build_via_insert:
        raise ConfigError("build_via_insert is not implemented; MATERIALIZE INDEX is required")
    drop_index(client, ds, quiet=True)
    client.command("SYSTEM FLUSH LOGS")
    started_us = client.scalar("SELECT toUnixTimestamp64Micro(now64(6))")
    t0 = time.time()
    gate = "allow_experimental_pdx_vector_similarity_index"
    has_gate = client.scalar(f"SELECT count() FROM system.settings WHERE name = '{gate}'")
    client.command(ddl + (f" SETTINGS {gate} = 1" if has_gate else ""))
    client.command(f"ALTER TABLE {table} MATERIALIZE INDEX {INDEX_NAME} SETTINGS mutations_sync = 2")
    wall = time.time() - t0
    client.command("SYSTEM FLUSH LOGS")
    part_log = client.rows(
        f"SELECT count(), sum(duration_ms), max(peak_memory_usage) FROM system.part_log "
        f"WHERE event_type = 'MutatePart' AND table = '{table}' AND toUnixTimestamp64Micro(event_time_microseconds) >= {started_us}"
    )[0]
    info = index_info(client, ds)
    info.update({
        "method": method, "params": params, "granularity": granularity, "ddl": ddl,
        "build_wall_s": round(wall, 3), "part_log_mutations": part_log[0],
        "part_log_duration_ms": part_log[1], "part_log_peak_memory_bytes": part_log[2],
    })
    print(f"[schema] index {method} on {table}: wall {wall:.1f} s, part_log {part_log[1]} ms, "
          f"peak mem {part_log[2]}, compressed {info['index_compressed_bytes']} B")
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(info, f, indent=1, default=str)
    return info


def index_info(client, ds):
    table = ds.table
    idx = client.rows(
        f"SELECT type_full, granularity, data_compressed_bytes, data_uncompressed_bytes, marks_bytes "
        f"FROM system.data_skipping_indices WHERE table = '{table}' AND name = '{INDEX_NAME}'"
    )
    col = client.rows(
        f"SELECT sum(column_data_compressed_bytes), sum(column_data_uncompressed_bytes), sum(rows), count() "
        f"FROM system.parts_columns WHERE table = '{table}' AND column = 'vec' AND active"
    )[0]
    info = {
        "table": table, "index": INDEX_NAME,
        "vec_compressed_bytes": col[0], "vec_uncompressed_bytes": col[1], "rows": col[2], "parts": col[3],
    }
    if idx:
        t, g, c, u, m = idx[0]
        info.update({"type_full": t, "granularity_ddl": g, "index_compressed_bytes": c,
                     "index_uncompressed_bytes": u, "index_marks_bytes": m,
                     "index_to_column_ratio": round(c / col[0], 4) if col[0] else None})
    else:
        info.update({"type_full": None, "index_compressed_bytes": None, "index_uncompressed_bytes": None})
    return info


def drop_index(client, ds, quiet=False):
    has = client.scalar(
        f"SELECT count() FROM system.data_skipping_indices WHERE table = '{ds.table}' AND name = '{INDEX_NAME}'"
    )
    if has:
        client.command(f"ALTER TABLE {ds.table} DROP INDEX {INDEX_NAME} SETTINGS mutations_sync = 2")
        if not quiet:
            print(f"[schema] dropped index {INDEX_NAME} on {ds.table}")
