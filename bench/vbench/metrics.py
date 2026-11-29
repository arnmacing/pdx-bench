"""Measurements from system.query_log, parsing of clickhouse-benchmark output,
the flat runs.jsonl row and its JSON-schema validation."""

import json
import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "schema_runs.json"

# ProfileEvents copied into the row as pe_<name> when present. The PDX / shared-bound names are
# those of the s3 binary (26.11, branch pdx-s3, journals WS-C C6/C7): PDXSearchScannedValues and
# PDXSearchPrunedVectors are filled by pdx_bond only; PDXSearchClustersTotal/Probed/
# VectorsInProbedClusters by the cwida IVF method `pdx` (flat granules < 2048 vectors are counted
# separately in PDXSearchFlatGranules); VectorSearchCandidatesReturned is incremented for every
# vector index, hnsw included.
PICKED_EVENTS = [
    "SelectedMarks", "SelectedRanges", "SelectedRows", "ReadCompressedBytes",
    "FilteringMarksWithSecondaryKeysMicroseconds",
    "USearchSearchCount", "USearchSearchVisitedMembers", "USearchSearchComputedDistances",
    "PDXSearchCount", "PDXSearchClustersTotal", "PDXSearchClustersProbed", "PDXSearchVectorsInProbedClusters",
    "PDXSearchFlatGranules", "PDXSearchFilteredCount", "PDXSearchScannedValues", "PDXSearchPrunedVectors",
    "VectorSearchSharedBoundTightenings", "VectorSearchSharedBoundSeededGranules", "VectorSearchCandidatesReturned",
    "PDXSearchKernelVariantMismatch",   # C9: searches whose cached granule was loaded with another kernel variant (must be 0)
    "QueryConditionCacheHits", "QueryConditionCacheMisses",
]


def _prefix_cond(prefix):
    # clickhouse-benchmark builds `<prefix>_<uuid>`; our own ids are `<prefix>_<n>`.
    # The trailing '_' keeps `rep1` from matching `rep10`.
    return f"startsWith(query_id, '{prefix}_')"


def query_log_stats(client, prefix):
    """Latency quantiles (microseconds), memory, read stats and summed ProfileEvents of all
    QueryFinish rows whose query_id starts with prefix. Flushes logs first."""
    client.command("SYSTEM FLUSH LOGS")
    cond = _prefix_cond(prefix)
    row = client.rows(
        "SELECT count(), "
        "quantilesExact(0.5, 0.9, 0.95, 0.99)(dateDiff('microsecond', query_start_time_microseconds, event_time_microseconds)), "
        "avg(dateDiff('microsecond', query_start_time_microseconds, event_time_microseconds)), "
        "min(dateDiff('microsecond', query_start_time_microseconds, event_time_microseconds)), "
        "max(dateDiff('microsecond', query_start_time_microseconds, event_time_microseconds)), "
        "quantileExact(0.5)(memory_usage), max(memory_usage), "
        "sum(read_rows), sum(read_bytes), sum(result_rows), "
        "toUnixTimestamp64Micro(min(query_start_time_microseconds)), toUnixTimestamp64Micro(max(event_time_microseconds)), "
        "sumMap(ProfileEvents) "
        f"FROM system.query_log WHERE type = 'QueryFinish' AND {cond}"
    )[0]
    errors = client.scalar(
        f"SELECT count() FROM system.query_log WHERE type IN ('ExceptionBeforeStart', 'ExceptionWhileProcessing') AND {cond}"
    )
    n = int(row[0])
    q = row[1]
    span_us = int(row[11]) - int(row[10]) if n else 0
    pe = row[12]   # sumMap(Map) arrives as a dict, sumMap(arrays) as a pair of arrays
    events = (dict(pe) if isinstance(pe, dict) else dict(zip(pe[0], pe[1]))) if n else {}
    return {
        "queries_finished": n, "errors": int(errors),
        "lat_p50_us": q[0] if n else None, "lat_p90_us": q[1] if n else None,
        "lat_p95_us": q[2] if n else None, "lat_p99_us": q[3] if n else None,
        "lat_mean_us": row[2] if n else None, "lat_min_us": row[3] if n else None, "lat_max_us": row[4] if n else None,
        "mem_p50_bytes": row[5] if n else None, "mem_max_bytes": row[6] if n else None,
        "read_rows": int(row[7]) if n else None, "read_bytes": int(row[8]) if n else None,
        "result_rows": int(row[9]) if n else None,
        "span_us": span_us,
        "qps": (n / (span_us / 1e6)) if span_us > 0 else None,
        "profile_events": {k: int(v) for k, v in events.items()},
    }


def export_query_log(client, prefix, out_path):
    """Per-query rows (one JSON per line) for later inspection."""
    sql = (
        "SELECT query_id, query_start_time_microseconds, "
        "dateDiff('microsecond', query_start_time_microseconds, event_time_microseconds) AS duration_us, "
        "memory_usage, read_rows, read_bytes, result_rows, ProfileEvents "
        f"FROM system.query_log WHERE type = 'QueryFinish' AND {_prefix_cond(prefix)} "
        "ORDER BY query_start_time_microseconds FORMAT JSONEachRow"
    )
    text = client.run_client(sql)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        f.write(text)


def async_metrics(client, pid=None):
    """MemoryResident (system.asynchronous_metrics; on macOS it is missing, so `ps -o rss` of the
    server pid is used) and the vector index cache size (CurrentMetrics in system.metrics)."""
    out = {}
    rows = client.rows("SELECT metric, value FROM system.asynchronous_metrics WHERE metric = 'MemoryResident'")
    if rows:
        out["MemoryResident"] = int(rows[0][1])
    elif pid:
        import subprocess
        res = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
        if res.stdout.strip().isdigit():
            out["MemoryResident"] = int(res.stdout.strip()) * 1024
    rows = client.rows("SELECT metric, value FROM system.metrics WHERE metric IN ('VectorSimilarityIndexCacheBytes', 'VectorSimilarityIndexCacheCells')")
    out.update({k: int(v) for k, v in rows})
    return out


# --- clickhouse-benchmark output ---------------------------------------------

_PCT_RE = re.compile(r"^(\d+(?:\.\d+)?)%\s+(\d+(?:\.\d+)?) sec\.", re.M)
_QPS_RE = re.compile(r"queries: (\d+), QPS: ([\d.]+)")


def parse_benchmark_output(text):
    """`clickhouse-benchmark --precise` report -> client-side percentiles (us) and QPS.
    With --cumulative off and --delay 0 the last report block is the whole run."""
    out = {}
    m = list(_QPS_RE.finditer(text))
    if m:
        out["client_queries"] = int(m[-1].group(1))
        out["client_qps"] = float(m[-1].group(2))
    pct = {}
    for p, sec in _PCT_RE.findall(text):
        pct[p] = int(round(float(sec) * 1e6))   # the last block wins
    for p, name in (("50", "client_p50_us"), ("90", "client_p90_us"), ("95", "client_p95_us"), ("99", "client_p99_us")):
        if p in pct:
            out[name] = pct[p]
    return out


# --- derived metrics -----------------------------------------------------------

def derived(events, n_queries, read_rows, dims, rows=None):
    """Per-query explanatory metrics from the summed ProfileEvents of a measurement:
    clusters_probed_per_query = PDXSearchClustersProbed / PDXSearchCount (per index granule searched),
    probed_fraction = PDXSearchClustersProbed / PDXSearchClustersTotal,
    vectors_in_probed_fraction = PDXSearchVectorsInProbedClusters / (rows * queries),
    coords_fraction = PDXSearchScannedValues / (rows * dims * queries)  (pdx_bond only),
    pruned_fraction = PDXSearchPrunedVectors / (rows * queries)          (pdx_bond only),
    candidates_per_query, shared-bound tightenings / seeded granules per query, plus
    selected_marks_per_query and read_rows_per_query for every method."""
    d = {}
    if not n_queries:
        return d
    total, probed = events.get("PDXSearchClustersTotal"), events.get("PDXSearchClustersProbed")
    searches = events.get("PDXSearchCount")
    if probed is not None and searches:
        d["clusters_probed_per_query"] = probed / searches
    if probed is not None and total:
        d["probed_fraction"] = probed / total
    in_probed = events.get("PDXSearchVectorsInProbedClusters")
    if in_probed is not None and rows:
        d["vectors_in_probed_fraction"] = in_probed / (rows * n_queries)
    scanned = events.get("PDXSearchScannedValues")
    if scanned and rows and dims:
        d["coords_fraction"] = scanned / (rows * dims * n_queries)
    pruned = events.get("PDXSearchPrunedVectors")
    if pruned is not None and rows and searches:
        d["pruned_fraction"] = pruned / (rows * n_queries)
    if "VectorSearchCandidatesReturned" in events:
        d["candidates_per_query"] = events["VectorSearchCandidatesReturned"] / n_queries
    if "VectorSearchSharedBoundTightenings" in events:
        d["bound_tightenings_per_query"] = events["VectorSearchSharedBoundTightenings"] / n_queries
    if "VectorSearchSharedBoundSeededGranules" in events:
        d["bound_seeded_per_query"] = events["VectorSearchSharedBoundSeededGranules"] / n_queries
    if "SelectedMarks" in events:
        d["selected_marks_per_query"] = events["SelectedMarks"] / n_queries
    if read_rows is not None:
        d["read_rows_per_query"] = read_rows / n_queries
    return d


# --- the row -------------------------------------------------------------------

def make_row(meta, sc, ds, phase, rep, stats, bench=None, quality=None, index=None, mem=None, extra=None):
    """One flat runs.jsonl row = (scenario x phase x repetition)."""
    row = {
        # identification
        "run_id": meta["run_id"], "scenario_id": sc["scenario_id"], "block": sc["block"],
        "phase": phase, "rep": rep, "profile": meta["profile"],
        "binary_sha256": meta["binary_sha256"], "binary_version": meta["binary_version"],
        "git_hash": meta.get("git_hash"), "machine": meta["machine"], "hostname": meta.get("hostname"),
        "timestamp": extra.pop("timestamp") if extra and "timestamp" in extra else None,
        # parameters
        "dataset": ds.id, "table": ds.table, "rows": ds.rows, "dims": ds.dims, "metric": ds.metric,
        "k": sc["k"], "method": sc["method"], "kind": sc["kind"], "granularity": sc["granularity"],
        "index_ddl": (index or {}).get("ddl"), "index_params": sc["index_params"],
        "search_params": sc["search_params"], "ablation": sc["ablation"],
        "filter": sc["filter"], "filter_predicate": sc["filter_predicate"],
        "selectivity_nominal": sc["selectivity_nominal"], "selectivity_measured": sc.get("selectivity_measured"),
        "filter_strategy": sc["filter_strategy"], "fetch_multiplier": sc["fetch_multiplier"],
        "rescoring": sc["settings"].get("vector_search_with_rescoring"),
        "pdx_kernels": sc["settings"].get("vector_search_pdx_kernels") if sc["kind"] in ("pdx", "pdx_scalar") else None,
        "settings": sc["settings"], "mode": sc["mode"], "concurrency": sc["concurrency"],
        "queries": stats.get("queries_finished"),
        # quality
        "recall_mean": None, "recall_p10": None, "recall_min": None, "recall_eps": None,
        # latency (server, microseconds) and client side
        "lat_p50_us": stats.get("lat_p50_us"), "lat_p90_us": stats.get("lat_p90_us"),
        "lat_p95_us": stats.get("lat_p95_us"), "lat_p99_us": stats.get("lat_p99_us"),
        "lat_mean_us": stats.get("lat_mean_us"), "lat_min_us": stats.get("lat_min_us"), "lat_max_us": stats.get("lat_max_us"),
        "client_p50_us": None, "client_p90_us": None, "client_p95_us": None, "client_p99_us": None, "client_qps": None,
        "qps": stats.get("qps"), "span_us": stats.get("span_us"), "errors": stats.get("errors", 0),
        # memory
        "mem_p50_bytes": stats.get("mem_p50_bytes"), "mem_max_bytes": stats.get("mem_max_bytes"),
        "rss_before_bytes": None, "rss_after_bytes": None, "vsi_cache_bytes": None, "vsi_cache_cells": None,
        # index
        "index_build_wall_s": None, "index_part_log_ms": None, "index_peak_memory_bytes": None,
        "index_compressed_bytes": None, "index_uncompressed_bytes": None, "index_to_column_ratio": None,
        "vec_compressed_bytes": None, "vec_uncompressed_bytes": None, "parts": None, "granules": None,
        # reads / events
        "read_rows": stats.get("read_rows"), "read_bytes": stats.get("read_bytes"), "result_rows": stats.get("result_rows"),
        "profile_events": stats.get("profile_events", {}),
        # thermal / background load
        "thermal_suspect": False, "canary_drift": None, "load_avg_1m": None,
        # artifacts
        "explain_path": None, "sql_path": None, "query_log_path": None, "explain_index": None,
    }
    if bench:
        for key in ("client_p50_us", "client_p90_us", "client_p95_us", "client_p99_us", "client_qps"):
            row[key] = bench.get(key)
    if quality:
        row.update(quality)
    if index:
        row.update({
            "index_build_wall_s": index.get("build_wall_s"), "index_part_log_ms": index.get("part_log_duration_ms"),
            "index_peak_memory_bytes": index.get("part_log_peak_memory_bytes"),
            "index_compressed_bytes": index.get("index_compressed_bytes"),
            "index_uncompressed_bytes": index.get("index_uncompressed_bytes"),
            "index_to_column_ratio": index.get("index_to_column_ratio"),
            "vec_compressed_bytes": index.get("vec_compressed_bytes"), "vec_uncompressed_bytes": index.get("vec_uncompressed_bytes"),
            "parts": index.get("parts"), "granules": (ds.rows + 8191) // 8192,
        })
    if mem:
        row.update(mem)
    for name in PICKED_EVENTS:
        if name in row["profile_events"]:
            row["pe_" + name] = row["profile_events"][name]
    row.update(derived(row["profile_events"], row["queries"], row["read_rows"], ds.dims, ds.rows))
    if extra:
        row.update(extra)
    return row


# --- schema ---------------------------------------------------------------------

def load_schema():
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def validate_row(row, schema=None):
    import jsonschema

    jsonschema.validate(row, schema or load_schema())


def read_runs(path):
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_runs(path):
    """All rows of runs.jsonl against schema_runs.json; raises on the first bad row."""
    import jsonschema

    schema = load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    rows = read_runs(path)
    for i, row in enumerate(rows):
        errors = sorted(validator.iter_errors(row), key=lambda e: list(e.path))
        if errors:
            e = errors[0]
            raise ValueError(f"{path}: row {i} ({row.get('scenario_id')}/{row.get('phase')}): "
                             f"{'/'.join(map(str, e.path))}: {e.message}")
    return len(rows)
