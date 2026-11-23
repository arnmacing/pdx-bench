"""`vbench diag-b8 --profile P --dataset D`: the B8 diagnostics of the plan on one binary.

Three questions, answered with numbers on one dataset (rows -> <runs>/results/diag_b8_<profile>_<ds>_<ts>/):
  (a) `vector_search_with_rescoring` 0 vs 1 for hnsw f32 and for pdx (n_probe = all and 16):
      recall@10, eps-recall, number of rows returned for LIMIT 100, relative error of the returned
      distances against float64 numpy (rescoring = 0 returns the distance stored in the index);
  (b) `use_query_condition_cache` 1 vs 0 with a `WHERE category < 10` filter (postfilter x1 and
      prefilter) repeated 3 times on the same queries: recall per pass, QueryConditionCacheHits,
      read rows, queries that returned fewer than k rows;
  (c) hnsw default quantization (bf16) vs f32 at ef 64 / 256, both with rescoring 0 and 1.
The result decides the `required_settings` of the profile (fail-close: only what is proven)."""

import json
import time
from pathlib import Path

import numpy as np

from . import config as cfg
from . import metrics
from .client import Client, vec_literal
from .datasets import Dataset
from .groundtruth import compute_gt, distances_np, recall_at_k, recall_eps
from .schema import add_index, drop_index, where_clause
from .server import Server

BASE_SETTINGS = {"max_threads": 8, "use_skip_indexes_for_top_k": 1, "use_top_k_dynamic_filtering": 1}
EF = "hnsw_candidate_list_size_for_search"
NP = "vector_search_pdx_n_probe"
RESCORE = "vector_search_with_rescoring"
QCC = "use_query_condition_cache"
N_PROBE_ALL = 1_000_000   # >= number of clusters of any granule -> all clusters are probed
EVENT_KEYS = ("PDXSearchCount", "PDXSearchClustersProbed", "PDXSearchClustersTotal", "PDXSearchVectorsInProbedClusters",
              "USearchSearchCount", "USearchSearchVisitedMembers", "SelectedMarks", "QueryConditionCacheHits",
              "QueryConditionCacheMisses", "VectorSearchCandidatesReturned")


class Diag:
    def __init__(self, machine, profile_name, dataset_id, queries=200, granularity=64, skip=()):
        self.m = machine
        self.profile = machine.profile(profile_name)
        self.server = Server(machine, self.profile)
        self.client = Client(machine, self.profile)
        self.ds = Dataset(machine, cfg.dataset_spec(dataset_id))
        self.n = queries
        self.granularity = granularity
        self.skip = set(skip)
        self.methods = set(self.profile.get("methods") or [])
        self.gt = {}
        self.rows = []
        self.tag = f"diag_b8_{profile_name}_{dataset_id}_{int(time.time())}"
        self.dir = machine.runs_dir / "results" / self.tag
        self.dir.mkdir(parents=True, exist_ok=True)

    # --- one measurement ------------------------------------------------------------

    def run_case(self, case, flt="none", limit=10, passes=1, **settings):
        """n queries through clickhouse-connect; recall/eps against GT; row counts; distance error;
        ProfileEvents per query. `passes` repeats the same queries (condition cache check)."""
        st = dict(BASE_SETTINGS, **settings)
        where = where_clause(flt)
        k = min(limit, 100)
        gt = self.gt[flt][: self.n]
        out = []
        for p in range(1, passes + 1):
            prefix = f"{self.tag}_{len(self.rows)}_{p}"
            ids = np.full((self.n, limit), -1, dtype=np.int64)
            short, err = 0, 0.0
            t0 = time.time()
            for i in range(self.n):
                q = self.ds.queries[i]
                res = self.client.rows(
                    f"SELECT id, {self.ds.metric}(vec, {vec_literal(q)}) AS d FROM {self.ds.table}{where} ORDER BY d LIMIT {limit}",
                    settings=dict(st, query_id=f"{prefix}_{i}"))
                ids[i, : len(res)] = [r[0] for r in res]
                if len(res) < limit:
                    short += 1
                if res:
                    true = distances_np(self.ds.train, q, np.array([r[0] for r in res]), self.ds.metric)
                    got = np.array([r[1] for r in res], dtype=np.float64)
                    err = max(err, float(np.max(np.abs(got - true) / np.maximum(true, 1e-9))))
            wall = time.time() - t0
            r, _ = recall_at_k(ids, gt, k)
            e, _ = recall_eps(ids, gt, self.ds, k)
            stats = metrics.query_log_stats(self.client, prefix)
            pe = stats["profile_events"]
            row = {"case": case, "pass": p, "filter": flt, "limit": limit, "settings": settings, "queries": self.n,
                   f"recall@{k}": round(r, 4), "eps_recall": round(e, 4), "short_results": short,
                   "max_rel_dist_err": round(err, 6), "p50_ms": round((stats["lat_p50_us"] or 0) / 1000, 1),
                   "wall_s": round(wall, 1), "read_rows_per_q": round((stats["read_rows"] or 0) / self.n),
                   "result_rows": stats["result_rows"], "errors": stats["errors"],
                   "events_per_q": {x: round(pe[x] / self.n, 2) for x in EVENT_KEYS if x in pe}}
            self.rows.append(row)
            out.append(row)
            with open(self.dir / "diag.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[diag] {case} pass {p}: recall@{k} {r:.4f} eps {e:.4f} short {short} dist_err {err:.2e} "
                  f"p50 {row['p50_ms']} ms read/q {row['read_rows_per_q']} {row['events_per_q']}", flush=True)
        return out

    def with_index(self, method, params, fn):
        info = add_index(self.client, self.ds, method, params, self.granularity)
        self.rows.append({"case": f"index_{method}", "build_wall_s": info["build_wall_s"], "peak_memory_bytes": info["part_log_peak_memory_bytes"],
                          "compressed_bytes": info["index_compressed_bytes"], "uncompressed_bytes": info["index_uncompressed_bytes"],
                          "ddl": info["ddl"]})
        with open(self.dir / "diag.jsonl", "a") as f:
            f.write(json.dumps(self.rows[-1]) + "\n")
        try:
            fn()
        finally:
            drop_index(self.client, self.ds, quiet=True)

    # --- the three questions -------------------------------------------------------------

    def condition_cache(self, method, point):
        """(b): the same filtered queries 3 times with the condition cache on, then 3 times off."""
        self.client.command("SYSTEM DROP QUERY CONDITION CACHE")
        for strategy in ("postfilter", "prefilter"):
            for qcc in (1, 0):
                self.client.command("SYSTEM DROP QUERY CONDITION CACHE")
                self.run_case(f"{method}_{strategy}_qcc{qcc}", flt="sel10", passes=3,
                              vector_search_filter_strategy=strategy, vector_search_index_fetch_multiplier=1,
                              **{QCC: qcc, RESCORE: 0}, **point)

    def hnsw(self, quant):
        def body():
            for ef in (64, 256):
                for resc in (0, 1):
                    self.run_case(f"hnsw_{quant}_ef{ef}_resc{resc}", **{EF: ef, RESCORE: resc, QCC: 0})
            for resc in (0, 1):
                self.run_case(f"hnsw_{quant}_ef64_resc{resc}_limit100", limit=100, **{EF: 64, RESCORE: resc, QCC: 0})
            if quant == "f32":
                self.condition_cache(f"hnsw_{quant}", {EF: 64})
        self.with_index("hnsw", {"quantization": quant, "m": 32, "ef_construction": 128}, body)

    def pdx(self):
        def body():
            for n_probe, name in ((N_PROBE_ALL, "all"), (16, "16")):
                for resc in (0, 1):
                    self.run_case(f"pdx_np{name}_resc{resc}", **{NP: n_probe, RESCORE: resc, QCC: 0})
                for resc in (0, 1):
                    self.run_case(f"pdx_np{name}_resc{resc}_limit100", limit=100, **{NP: n_probe, RESCORE: resc, QCC: 0})
            self.condition_cache("pdx", {NP: 16})
        self.with_index("pdx", {}, body)

    # --- driver --------------------------------------------------------------------------

    def run(self, keep_server=False):
        self.server.start()
        self.client._http = None
        t0 = time.time()
        try:
            self.client.check_settings(list(BASE_SETTINGS) + [EF, RESCORE, QCC, "vector_search_filter_strategy",
                                                               "vector_search_index_fetch_multiplier"] + ([NP] if "pdx" in self.methods else []))
            for flt in ("none", "sel10"):
                self.gt[flt] = compute_gt(self.client, self.ds, flt)[0]
            drop_index(self.client, self.ds, quiet=True)
            if "hnsw" in self.methods and "hnsw_f32" not in self.skip:
                self.hnsw("f32")
            if "hnsw" in self.methods and "hnsw_bf16" not in self.skip:
                self.hnsw("bf16")
            if "pdx" in self.methods and "pdx" not in self.skip:
                self.pdx()
        finally:
            if not keep_server:
                self.server.stop()
        self.write_summary(time.time() - t0)
        return self.dir

    def write_summary(self, seconds):
        lines = [f"# B8 diagnostics: profile {self.profile['name']}, dataset {self.ds.id}, {self.n} queries, "
                 f"GRANULARITY {self.granularity}, {seconds:.0f} s", "",
                 "| case | pass | filter | LIMIT | recall | eps-recall | short results | max rel. dist. err | p50 ms | read rows/q | events/q |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in self.rows:
            if r["case"].startswith("index_"):
                lines.append(f"| {r['case']} | build {r['build_wall_s']} s, peak {r['peak_memory_bytes']} B, "
                             f"{r['compressed_bytes']} / {r['uncompressed_bytes']} B | | | | | | | | | |")
                continue
            rec = next(v for k, v in r.items() if k.startswith("recall@"))
            ev = ", ".join(f"{k.replace('PDXSearch', 'PDX').replace('USearchSearch', 'US').replace('QueryConditionCache', 'QCC')}={v}"
                           for k, v in r["events_per_q"].items())
            lines.append(f"| {r['case']} | {r['pass']} | {r['filter']} | {r['limit']} | {rec:.4f} | {r['eps_recall']:.4f} | "
                         f"{r['short_results']} | {r['max_rel_dist_err']:.2e} | {r['p50_ms']} | {r['read_rows_per_q']} | {ev} |")
        (self.dir / "summary.md").write_text("\n".join(lines) + "\n")
        print(f"\n[diag] {len(self.rows)} rows -> {self.dir}/summary.md")


def run_all(machine, profile_name, dataset_id, queries=200, granularity=64, skip=(), keep_server=False):
    return Diag(machine, profile_name, dataset_id, queries=queries, granularity=granularity, skip=skip).run(keep_server=keep_server)
