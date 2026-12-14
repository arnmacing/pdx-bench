"""`vbench run <experiment.yaml>`: the measurement protocol.

start server -> fail-close settings check -> run_meta.json (env snapshot) -> per dataset:
verify table + GT -> per index block: build index (timed) -> cold pass (restart + DROP caches,
first N queries) -> per scenario: warmup -> recall pass -> measure x R (clickhouse-benchmark,
quantiles from system.query_log) -> cooldown; canary every 10 scenarios -> DROP INDEX.
Rows go to results/<run_id>/runs.jsonl; finished scenarios are skipped on a re-run."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import config as cfg
from . import metrics, scenarios
from .client import Client, vec_literal
from .config import ConfigError
from .datasets import Dataset
from .groundtruth import compute_gt, recall_at_k, recall_eps
from .schema import INDEX_NAME, add_index, drop_index, index_expression, index_info, selectivity, where_clause
from .server import Server, drop_caches

ENV_SNAPSHOT = cfg.BENCH_DIR / "env_snapshot.sh"
DEFAULTS = {
    "repeats": 3, "queries": 1000, "warmup": 100, "cold_queries": 20,
    "cooldown_s": 15, "cooldown_after_build_s": 60, "canary_every": 10, "canary_iterations": 50,
    "canary_drift_limit": 0.15, "canary_pause_s": 120,
}


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_avg_1m():
    try:
        return round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        return None


BUSY_LOAD_FACTOR = 2.0   # load average above this many times the core count marks the row machine_busy


def search_sql(ds, sc, q, select="id", with_format_null=False):
    """The query of a scenario for query vector q. The same text is used for the recall pass
    (select = id) and for clickhouse-benchmark (FORMAT Null)."""
    sql = (f"SELECT {select} FROM {ds.table}{where_clause(sc['filter'])} "
           f"ORDER BY {ds.metric}(vec, {vec_literal(q)}) LIMIT {sc['k']}")
    return sql + " FORMAT Null" if with_format_null else sql


def settings_args(settings):
    return [f"--{k}={v}" for k, v in settings.items()]


def run_benchmark(binary, host, tcp_port, sql_path, prefix, iterations=None, settings=None, concurrency=1,
                  timelimit=None, randomize=False, query=None):
    """clickhouse-benchmark --precise; queries come from sql_path (one per line) or --query.
    Returns the parsed client-side report (metrics.parse_benchmark_output)."""
    cmd = [str(binary), "benchmark", "--host", host, "--port", str(tcp_port),
           "--concurrency", str(concurrency), "--delay", "0", "--precise", "--query_id_prefix", prefix]
    if iterations:
        cmd += ["--iterations", str(iterations)]
    if timelimit:
        cmd += ["--timelimit", str(timelimit)]
    if randomize:
        cmd += ["--randomize"]
    if query:
        cmd += ["--query", query]
    cmd += settings_args(settings or {})
    stdin = open(sql_path, "rb") if sql_path else subprocess.DEVNULL
    try:
        res = subprocess.run(cmd, stdin=stdin, capture_output=True, text=True, timeout=7200)
    finally:
        if sql_path:
            stdin.close()
    text = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        raise RuntimeError(f"clickhouse-benchmark failed ({res.returncode}) for {prefix}:\n{text[-2000:]}")
    return metrics.parse_benchmark_output(text)


class Runner:
    def __init__(self, machine, exp, config_name, resume=True, keep_server=False, limit=None, machine_busy=False):
        self.m = machine
        self.exp = exp
        self.config_name = str(config_name)
        self.run_id = exp["run_id"]
        self.profile = machine.profile(exp["profile"])
        # Experiment-level server overrides (e.g. vector_similarity_index_cache_size): only keys the machine
        # config already has, so a typo fails instead of being silently ignored. Recorded in run_meta via
        # machine_config and dumps/config.xml.
        overrides = exp.get("server_overrides") or {}
        unknown = sorted(set(overrides) - set(machine.server))
        if unknown:
            raise ConfigError(f"server_overrides: unknown keys {unknown} (machine server has {sorted(machine.server)})")
        if overrides:
            machine.server = {**machine.server, **overrides}
            machine.raw = {**machine.raw, "server": machine.server}
        self.resume = resume
        # Invocation tag in every query_id prefix: a resumed run re-measures a rep under the same scenario id, and
        # without the tag query_log_stats would mix the old (deleted) rep's queries with the new ones (seen on
        # 2026-12-15: p99 937 s of a re-measured rep came from the 2026-12-01 queries of the same prefix).
        self.attempt = "a" + time.strftime("%Y%m%d%H%M%S")
        self.keep_server = keep_server
        self.limit = limit
        # True when other heavy work (e.g. a ClickHouse build) runs on the machine: timing
        # numbers of the run are then not representative and every row carries the flag.
        self.machine_busy = bool(machine_busy or exp.get("machine_busy", False))
        self.ncpu = os.cpu_count() or 1
        self.p = {k: exp.get(k, v) for k, v in DEFAULTS.items()}
        self.dir = machine.runs_dir / "results" / self.run_id
        for sub in ("sql", "query_log", "explain", "index", "dumps"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.runs_path = self.dir / "runs.jsonl"
        self.canary_path = self.dir / "canary.csv"
        self.server = Server(machine, self.profile)
        self.client = Client(machine, self.profile)
        self.schema = metrics.load_schema()
        self.meta = None
        self.done = set()
        self.cold_blocks = set()   # blocks that already have a cold row
        self.scenarios_done = 0
        self.thermal_suspect = False
        self.canary_drift = None
        self.canary_base = {}
        # kernel variant (vector_search_pdx_kernels) of the granules currently in the server's vector index
        # cache: None = nothing of `pdx` loaded since the last restart / DROP CACHE (C9 protocol)
        self.cached_kernels = None
        self.log_file = open(self.dir / "run.log", "a")

    # --- helpers --------------------------------------------------------------

    def log(self, msg):
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def sleep(self, seconds, why):
        if seconds > 0:
            self.log(f"sleep {seconds} s ({why})")
            time.sleep(seconds)

    def load_flags(self):
        """load_avg_1m of the moment and machine_busy (flag from the CLI/YAML, or load > factor x cores)."""
        la = load_avg_1m()
        busy = self.machine_busy or (la is not None and la > BUSY_LOAD_FACTOR * self.ncpu)
        return {"load_avg_1m": la, "machine_busy": bool(busy)}

    def append_row(self, row):
        metrics.validate_row(row, self.schema)
        with open(self.runs_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self.done.add((row["scenario_id"], row["phase"], row["rep"]))

    def load_done(self):
        self.done = set()
        if not self.resume:
            return
        for row in metrics.read_runs(self.runs_path):
            self.done.add((row["scenario_id"], row["phase"], row["rep"]))
            if row["phase"] == "cold":
                self.cold_blocks.add(row["block"])

    def scenario_complete(self, sc):
        phase = "throughput" if sc["mode"] == "throughput" else "measure"
        return all((sc["scenario_id"], phase, r) in self.done for r in range(1, self.p["repeats"] + 1))

    def benchmark(self, sql_path, prefix, **kw):
        return run_benchmark(self.profile["binary"], self.client.host, self.client.tcp_port, sql_path, prefix, **kw)

    def restart_cold(self):
        self.log("cold: restart server + DROP VECTOR SIMILARITY INDEX / MARK / UNCOMPRESSED caches")
        self.server.restart()
        self.client._http = None
        drop_caches(self.client)
        self.cached_kernels = None

    def ensure_kernels(self, sc):
        """C9 protocol: the kernel variant (auto / scalar) is bound to the cached granule, so before the first
        query of a `pdx` scenario whose vector_search_pdx_kernels differs from what is in the cache the
        vector index cache is dropped (the warmup then reloads the granules with the variant of the query).
        PDXSearchKernelVariantMismatch of the measurement must then be 0 (checked in run_scenario)."""
        if sc["kind"] not in scenarios.PDX_KINDS:
            return
        want = str(sc["settings"].get(scenarios.KERNELS_SETTING, "auto"))
        if self.cached_kernels is not None and self.cached_kernels != want:
            self.log(f"kernels {self.cached_kernels} -> {want}: SYSTEM DROP VECTOR SIMILARITY INDEX CACHE")
            self.client.command("SYSTEM DROP VECTOR SIMILARITY INDEX CACHE")
        self.cached_kernels = want

    # --- run_meta -------------------------------------------------------------

    def env_snapshot(self):
        cmd = ["bash", str(ENV_SNAPSHOT), str(self.profile["binary"]), str(self.profile.get("repo") or "")]
        if self.profile.get("build_dir"):
            cmd.append(str(self.profile["build_dir"]))
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            return json.loads(res.stdout.strip().splitlines()[-1])
        except Exception as e:  # the snapshot is informative, a failure must not stop the run
            self.log(f"env_snapshot.sh failed: {e}")
            return {"error": str(e)}

    def write_meta(self, scs):
        build = self.client.build_options()
        keep = ("VERSION_DESCRIBE", "GIT_HASH", "GIT_BRANCH", "BUILD_TYPE", "CXX_COMPILER", "CXX_FLAGS", "USE_USEARCH", "USE_PDX")
        self.meta = {
            "run_id": self.run_id, "started": now_iso(), "config": self.config_name, "experiment": self.exp,
            "machine": self.m.name, "machine_config": self.m.raw, "profile": self.profile["name"],
            "binary": str(self.profile["binary"]), "binary_sha256": self.server.verify_binary(),
            "binary_version": self.client.version(), "git_hash": build.get("GIT_HASH"),
            "build_options": {k: build.get(k) for k in keep if k in build},
            "hostname": None, "env_snapshot": self.env_snapshot(),
            "scenarios": len(scs), "protocol": dict(self.p), "machine_busy": self.machine_busy,
            "load_avg_at_start": (lambda la: list(la) if la else None)(os.getloadavg() if hasattr(os, "getloadavg") else None),
            "cpu_count": self.ncpu, "busy_load_factor": BUSY_LOAD_FACTOR,
            "cold_protocol": "restart server + SYSTEM DROP VECTOR SIMILARITY INDEX CACHE / MARK CACHE / UNCOMPRESSED CACHE; "
                             "OS page cache warm (no purge)",
        }
        self.meta["hostname"] = (self.meta["env_snapshot"] or {}).get("hostname")
        with open(self.dir / "run_meta.json", "w") as f:
            json.dump(self.meta, f, indent=1, ensure_ascii=False, default=str)
        self.client.dump_server_info(self.dir / "dumps")
        (self.dir / "dumps" / "config.xml").write_text(self.server.config_file.read_text())

    # --- main loop -----------------------------------------------------------

    def run(self):
        scs = scenarios.expand(self.exp, self.profile.get("required_settings"))
        if self.limit:
            scs = scs[: self.limit]
        scenarios.write_tsv(scs, self.dir / "scenarios.tsv")
        self.log(f"run {self.run_id}: {len(scs)} scenarios, profile {self.profile['name']} -> {self.dir}")
        self.server.start()
        self.client._http = None
        self.client.check_settings(scenarios.all_setting_names(self.exp, self.profile))  # fail-close
        self.write_meta(scs)
        self.load_done()
        if self.done:
            self.log(f"resume: {len(self.done)} rows already in runs.jsonl")

        datasets = {}
        try:
            # blocks in scenario order (scenarios of one block are contiguous)
            blocks = []
            for sc in scs:
                if not blocks or blocks[-1][0] != sc["block"]:
                    blocks.append((sc["block"], []))
                blocks[-1][1].append(sc)
            for bi, (block_id, block_scs) in enumerate(blocks):
                pending = [sc for sc in block_scs if not self.scenario_complete(sc)]
                if not pending:
                    self.log(f"block {block_id}: all {len(block_scs)} scenarios done, skipping")
                    self.scenarios_done += len(block_scs)
                    continue
                ds = datasets.get(pending[0]["dataset"])
                if ds is None:
                    ds = self.prepare_dataset(pending[0]["dataset"], scs)
                    datasets[ds.id] = ds
                nxt = blocks[bi + 1][1][0] if bi + 1 < len(blocks) else None
                cur = pending[0]
                keep = (nxt is not None and nxt["dataset"] == ds.id and nxt["kind"] != "exact" and cur["kind"] != "exact"
                        and nxt["granularity"] == cur["granularity"]
                        and index_expression(nxt["kind"], ds.metric, ds.dims, nxt["index_params"])
                        == index_expression(cur["kind"], ds.metric, ds.dims, cur["index_params"]))
                self.run_block(block_id, ds, pending, len(block_scs) - len(pending), keep_index=keep)
            n = metrics.validate_runs(self.runs_path)
            self.log(f"done: {n} rows in {self.runs_path} valid against schema_runs.json")
        finally:
            if not self.keep_server:
                self.server.stop()
            self.log_file.close()

    def prepare_dataset(self, dataset_id, scs):
        ds = Dataset(self.m, cfg.dataset_spec(dataset_id))
        count = self.client.scalar(f"SELECT count() FROM {ds.table}")
        if count != ds.rows:
            raise ConfigError(f"{ds.table}: count() = {count}, expected {ds.rows}; run prepare-data first")
        filters = sorted({sc["filter"] for sc in scs if sc["dataset"] == dataset_id})
        ds.gt = {}
        ds.sel = {}
        for flt in filters:
            ids, dists, info = compute_gt(self.client, ds, flt)
            ds.gt[flt] = ids
            ds.sel[flt] = selectivity(self.client, ds, flt)
            self.log(f"dataset {ds.id}: GT {flt} {'cached' if info['cached'] else 'computed'}, selectivity {ds.sel[flt]:.4f}")
        return ds

    # --- index block ------------------------------------------------------------

    def ensure_index(self, ds, sc):
        """Build the index of the block (or reuse an identical existing one after a crash)."""
        out = self.dir / "index" / f"{sc['block']}.json"
        expr = index_expression(sc["kind"], ds.metric, ds.dims, sc["index_params"])
        have = index_info(self.client, ds)
        if have.get("type_full") == expr and have.get("granularity_ddl") == sc["granularity"]:
            # the index on the table is the one this block needs: after a crash (own JSON) or built
            # by the previous block with the identical DDL (e.g. an ablation block of the same method)
            ddl = f"ALTER TABLE {ds.table} ADD INDEX {INDEX_NAME} vec TYPE {expr} GRANULARITY {sc['granularity']}"
            for cand in [out] + sorted(self.dir.glob("index/*.json")):
                if cand.exists():
                    with open(cand) as f:
                        info = json.load(f)
                    if info.get("ddl") == ddl:
                        self.log(f"index of block {sc['block']} already present (same DDL as {cand.stem}), reusing")
                        if cand != out:
                            with open(out, "w") as f:
                                json.dump(dict(info, reused_from_block=cand.stem), f, indent=1, default=str)
                        return info
        info = add_index(self.client, ds, sc["kind"], sc["index_params"], sc["granularity"], out_json=out,
                         build_via_insert=self.profile.get("build_via_insert", False))
        self.log(f"index {sc['block']}: wall {info['build_wall_s']} s, peak {info['part_log_peak_memory_bytes']} B, "
                 f"compressed {info['index_compressed_bytes']} B")
        self.sleep(self.p["cooldown_after_build_s"], "cooldown after build")
        return info

    def run_block(self, block_id, ds, pending, n_skipped, keep_index=False):
        """keep_index: the next block needs an index with the identical DDL (ablation block) - leave it
        on the table so that ensure_index reuses it instead of rebuilding."""
        first = pending[0]
        is_ann = first["kind"] != "exact"
        self.log(f"block {block_id}: {len(pending)} scenarios ({n_skipped} already done)")
        if is_ann:
            index = self.ensure_index(ds, first)
        else:
            drop_index(self.client, ds, quiet=True)
            index = index_info(self.client, ds)
        for sc in pending:
            sc["selectivity_measured"] = ds.sel[sc["filter"]]
        if block_id not in self.cold_blocks:
            self.cold_pass(ds, first, index)
            self.cold_blocks.add(block_id)
        for sc in pending:
            if self.scenarios_done % self.p["canary_every"] == 0:
                self.canary(ds)
            self.run_scenario(ds, sc, index)
            self.scenarios_done += 1
        if is_ann and not keep_index:
            drop_index(self.client, ds)
        elif is_ann:
            self.log(f"block {block_id}: index kept for the next block (same DDL)")

    def cold_pass(self, ds, sc, index):
        self.restart_cold()
        prefix = f"{self.run_id}_{sc['scenario_id']}_cold_{self.attempt}"
        n = min(self.p["cold_queries"], len(ds.queries))
        self.ensure_kernels(sc)
        rss0 = metrics.async_metrics(self.client, self.server.pid())
        t0 = time.time()
        for i in range(n):
            self.client.rows(search_sql(ds, sc, ds.queries[i]), settings=dict(sc["settings"], query_id=f"{prefix}_{i}"))
        stats = metrics.query_log_stats(self.client, prefix)
        row = metrics.make_row(self.meta, sc, ds, "cold", 0, stats, index=index,
                               mem={"rss_before_bytes": rss0.get("MemoryResident")},
                               extra=dict({"timestamp": now_iso(), "thermal_suspect": self.thermal_suspect},
                                          **self.load_flags()))
        self.append_row(row)
        self.log(f"cold {sc['scenario_id']}: {n} queries, p50 {stats['lat_p50_us']} us, max {stats['lat_max_us']} us "
                 f"({time.time() - t0:.1f} s)")

    # --- one scenario -------------------------------------------------------------

    def sql_file(self, ds, sc):
        """One file per (dataset, filter, k): Q queries, one per line, FORMAT Null."""
        path = self.dir / "sql" / f"{ds.id}_{sc['filter']}_k{sc['k']}.sql"
        if not path.exists():
            n = min(self.p["queries"], len(ds.queries))
            with open(path, "w") as f:
                for q in ds.queries[:n]:
                    f.write(search_sql(ds, sc, q, with_format_null=True) + "\n")
        return path

    def recall_pass(self, ds, sc):
        n = min(self.p["queries"], len(ds.queries))
        prefix = f"{self.run_id}_{sc['scenario_id']}_recall_{self.attempt}"
        ids = np.full((n, sc["k"]), -1, dtype=np.int64)
        for i in range(n):
            rows = self.client.rows(search_sql(ds, sc, ds.queries[i]), settings=dict(sc["settings"], query_id=f"{prefix}_{i}"))
            ids[i, : len(rows)] = [r[0] for r in rows]
        gt = ds.gt[sc["filter"]][:n]
        mean, per = recall_at_k(ids, gt, sc["k"])
        eps, _ = recall_eps(ids, gt, ds, sc["k"])
        return {"recall_mean": mean, "recall_p10": float(np.percentile(per, 10)), "recall_min": float(per.min()),
                "recall_eps": eps}

    def explain(self, ds, sc):
        sql = "EXPLAIN indexes = 1 " + search_sql(ds, sc, ds.queries[0])
        text = "\n".join(r[0] for r in self.client.rows(sql, settings=sc["settings"]))
        path = self.dir / "explain" / f"{sc['scenario_id']}.txt"
        path.write_text(sql + "\n\n" + text + "\n")
        return str(path), (INDEX_NAME in text)

    def run_scenario(self, ds, sc, index):
        sid = sc["scenario_id"]
        t_start = time.time()
        sql_path = self.sql_file(ds, sc)
        n = min(self.p["queries"], len(ds.queries))
        self.log(f"scenario {self.scenarios_done + 1}: {sid}")
        self.ensure_kernels(sc)
        rss0 = metrics.async_metrics(self.client, self.server.pid())
        # warmup: first `warmup` queries, not logged
        self.benchmark(sql_path, f"{self.run_id}_{sid}_warm", iterations=min(self.p["warmup"], n),
                       settings=dict(sc["settings"], log_queries=0))
        cache = metrics.async_metrics(self.client, self.server.pid())
        quality = self.recall_pass(ds, sc) if sc["mode"] == "latency" else None
        explain_path, explain_index = self.explain(ds, sc)
        ql_path = self.dir / "query_log" / f"{sid}.jsonl"
        for rep in range(1, self.p["repeats"] + 1):
            phase = "throughput" if sc["mode"] == "throughput" else "measure"
            if (sid, phase, rep) in self.done:
                continue
            prefix = f"{self.run_id}_{sid}_{phase}{rep}_{self.attempt}"
            settings = dict(sc["settings"], log_queries=1)
            if sc["mode"] == "throughput":
                thr = self.exp["throughput"]
                bench = self.benchmark(sql_path, prefix, settings=settings, concurrency=sc["concurrency"],
                                       timelimit=thr.get("timelimit_s", 30), randomize=True)
            else:
                bench = self.benchmark(sql_path, prefix, iterations=n, settings=settings)
            stats = metrics.query_log_stats(self.client, prefix)
            metrics.export_query_log(self.client, prefix, ql_path)
            rss1 = metrics.async_metrics(self.client, self.server.pid())
            mem = {"rss_before_bytes": rss0.get("MemoryResident"), "rss_after_bytes": rss1.get("MemoryResident"),
                   "vsi_cache_bytes": cache.get("VectorSimilarityIndexCacheBytes"),
                   "vsi_cache_cells": cache.get("VectorSimilarityIndexCacheCells")}
            extra = {"timestamp": now_iso(), "thermal_suspect": self.thermal_suspect, "canary_drift": self.canary_drift,
                     "explain_path": explain_path, "sql_path": str(sql_path), "query_log_path": str(ql_path),
                     "explain_index": explain_index, **self.load_flags()}
            row = metrics.make_row(self.meta, sc, ds, phase, rep, stats, bench=bench, quality=quality, index=index,
                                   mem=mem, extra=extra)
            if stats["errors"]:
                self.log(f"WARNING: {stats['errors']} failed queries in {prefix}")
            mismatch = stats["profile_events"].get("PDXSearchKernelVariantMismatch", 0)
            if mismatch:
                self.log(f"WARNING: PDXSearchKernelVariantMismatch = {mismatch} in {prefix} "
                         f"(granules searched with another kernel variant than requested)")
            self.append_row(row)
            self.log(f"  {phase} rep {rep}: p50 {stats['lat_p50_us']} us, p95 {stats['lat_p95_us']} us, "
                     f"p99 {stats['lat_p99_us']} us, qps {stats['qps'] and round(stats['qps'], 2)}, "
                     f"recall {quality and round(quality['recall_mean'], 4)}, explain_index {explain_index}"
                     + (f", kernels {row['pdx_kernels']} (mismatch {mismatch})" if row.get("pdx_kernels") else ""))
        self.log(f"  scenario {sid} took {time.time() - t_start:.0f} s")
        self.sleep(self.p["cooldown_s"], "cooldown")

    # --- canary ---------------------------------------------------------------------

    def canary(self, ds):
        """A fixed exact query (query 0, k=10) x N iterations; p50 drift vs the first canary of
        the dataset flags thermal throttling (thermal_suspect on following rows + pause)."""
        n = sum(1 for _ in open(self.canary_path)) - 1 if self.canary_path.exists() else 0
        prefix = f"{self.run_id}_canary{n}_{self.attempt}"
        sql = search_sql(ds, {"filter": "none", "k": 10}, ds.queries[0], with_format_null=True)
        settings = dict(self.exp.get("settings") or {}, use_skip_indexes=0, log_queries=1)
        self.benchmark(None, prefix, iterations=self.p["canary_iterations"], settings=settings, query=sql)
        p50 = metrics.query_log_stats(self.client, prefix)["lat_p50_us"]
        if ds.id not in self.canary_base:   # baseline = first canary of the dataset, also after a resume
            for line in (self.canary_path.read_text().splitlines()[1:] if self.canary_path.exists() else []):
                cols = line.split(",")
                if cols[3] == ds.id:
                    self.canary_base[ds.id] = float(cols[4])
                    break
        base = self.canary_base.setdefault(ds.id, p50)
        self.canary_drift = p50 / base - 1 if base else None
        self.thermal_suspect = bool(self.canary_drift is not None and self.canary_drift > self.p["canary_drift_limit"])
        if not self.canary_path.exists():
            self.canary_path.write_text("timestamp,canary,scenarios_done,dataset,p50_us,drift,thermal_suspect\n")
        with open(self.canary_path, "a") as f:
            f.write(f"{now_iso()},{n},{self.scenarios_done},{ds.id},{p50},{self.canary_drift:.4f},{int(self.thermal_suspect)}\n")
        self.log(f"canary {n}: p50 {p50} us, drift {self.canary_drift:+.1%}" + (" THERMAL SUSPECT" if self.thermal_suspect else ""))
        if self.thermal_suspect:
            self.sleep(self.p["canary_pause_s"], "thermal pause")
