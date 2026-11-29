"""runs.jsonl -> scenarios.csv (one row per scenario: median over repetitions, min/max of the
latency quantiles, cold p50 of the index block) and recall.csv. Validates the rows first."""

import json
from pathlib import Path

import pandas as pd

from . import metrics

ID_COLS = ["run_id", "scenario_id", "block", "profile", "binary_version", "dataset", "rows", "dims", "metric", "k",
           "method", "kind", "granularity", "filter", "selectivity_nominal", "selectivity_measured",
           "filter_strategy", "fetch_multiplier", "rescoring", "pdx_kernels", "mode", "concurrency", "queries", "explain_index",
           "index_ddl", "index_build_wall_s", "index_part_log_ms", "index_peak_memory_bytes",
           "index_compressed_bytes", "index_uncompressed_bytes", "index_to_column_ratio",
           "vec_compressed_bytes", "vec_uncompressed_bytes", "parts", "granules",
           "recall_mean", "recall_p10", "recall_min", "recall_eps"]
MEDIAN_COLS = ["lat_p50_us", "lat_p90_us", "lat_p95_us", "lat_p99_us", "lat_mean_us", "lat_min_us", "lat_max_us",
               "client_p50_us", "client_p95_us", "client_p99_us", "client_qps", "qps", "mem_p50_bytes", "mem_max_bytes",
               "rss_after_bytes", "vsi_cache_bytes", "read_rows", "read_bytes", "errors",
               "coords_fraction", "pruned_fraction", "clusters_probed_per_query", "probed_fraction",
               "vectors_in_probed_fraction", "candidates_per_query", "bound_tightenings_per_query",
               "bound_seeded_per_query", "selected_marks_per_query", "read_rows_per_query", "load_avg_1m"]
MINMAX_COLS = ["lat_p50_us", "lat_p95_us", "lat_p99_us", "qps"]


def sweep_columns(row):
    """The swept setting of a scenario as (name, value); None for single-point methods."""
    sp = row.get("search_params") or {}
    if not sp:
        return None, None
    name = sorted(sp)[0]
    return name, sp[name]


def load_runs(run_dir):
    run_dir = Path(run_dir)
    metrics.validate_runs(run_dir / "runs.jsonl")
    rows = metrics.read_runs(run_dir / "runs.jsonl")
    df = pd.DataFrame(rows)
    df["sweep_name"], df["sweep_value"] = zip(*[sweep_columns(r) for r in rows])
    df["ablation_json"] = [json.dumps(r.get("ablation") or {}, sort_keys=True) for r in rows]
    df["settings_json"] = [json.dumps(r.get("settings") or {}, sort_keys=True) for r in rows]
    return df


def aggregate(run_dir):
    run_dir = Path(run_dir)
    df = load_runs(run_dir)
    meas = df[df["phase"].isin(["measure", "throughput"])]
    pe_cols = sorted(c for c in df.columns if c.startswith("pe_"))
    num_cols = [c for c in MEDIAN_COLS + pe_cols if c in meas.columns]

    out = []
    for sid, g in meas.groupby("scenario_id", sort=False):
        first = g.iloc[0]
        row = {c: first[c] for c in ID_COLS if c in g.columns}
        row.update({"sweep_name": first["sweep_name"], "sweep_value": first["sweep_value"],
                    "ablation": first["ablation_json"], "settings": first["settings_json"],
                    "n_reps": len(g), "thermal_suspect": bool(g["thermal_suspect"].any()),
                    "machine_busy": bool(g["machine_busy"].any()) if "machine_busy" in g else False})
        for c in num_cols:
            row[c] = g[c].median() if g[c].notna().any() else None
        for c in MINMAX_COLS:
            if c in g.columns and g[c].notna().any():
                row[c + "_min"] = g[c].min()
                row[c + "_max"] = g[c].max()
        out.append(row)
    scen = pd.DataFrame(out)

    # cold p50 of the index block (first N queries after restart + DROP caches)
    cold = df[df["phase"] == "cold"].groupby("block")[["lat_p50_us", "lat_max_us", "lat_mean_us"]].first()
    cold.columns = ["cold_p50_us", "cold_max_us", "cold_mean_us"]
    scen = scen.merge(cold, left_on="block", right_index=True, how="left")

    scen.to_csv(run_dir / "scenarios.csv", index=False)
    rec_cols = ["scenario_id", "dataset", "method", "kind", "k", "filter", "filter_strategy", "fetch_multiplier",
                "sweep_name", "sweep_value", "ablation", "recall_mean", "recall_p10", "recall_min", "recall_eps", "lat_p50_us"]
    scen[[c for c in rec_cols if c in scen.columns]].to_csv(run_dir / "recall.csv", index=False)
    print(f"[aggregate] {len(df)} rows -> {len(scen)} scenarios: {run_dir / 'scenarios.csv'}, {run_dir / 'recall.csv'}")
    return scen


def load_scenarios(run_dir):
    run_dir = Path(run_dir)
    path = run_dir / "scenarios.csv"
    if not path.exists():
        aggregate(run_dir)
    return pd.read_csv(path)


def load_meta(run_dir):
    with open(Path(run_dir) / "run_meta.json") as f:
        return json.load(f)
