"""`vbench validate --profile P --dataset D`: stand validation V1-V10 from the plan.

Each check returns PASS / FAIL / SKIPPED (not applicable to this binary or dataset, with the
reason) or WARN (an observed property worth knowing that does not fail the run). Exit code 1
on any FAIL. Report: table on stdout + JSON in <runs>/results/validate/."""

import json
import time
from pathlib import Path

import numpy as np

from . import config as cfg
from . import metrics
from .client import Client
from .datasets import Dataset
from .groundtruth import compute_gt, recall_at_k, recall_eps, run_exact
from .runner import run_benchmark, search_sql
from .schema import FILTERS, INDEX_NAME, add_index, drop_index, selectivity
from .server import Server

BASE_SETTINGS = {"max_threads": 8, "use_skip_indexes_for_top_k": 1, "use_top_k_dynamic_filtering": 1,
                 "use_query_condition_cache": 0}
HNSW_PARAMS = {"quantization": "f32", "m": 32, "ef_construction": 128}
EF_SETTING = "hnsw_candidate_list_size_for_search"
NP_SETTING = "vector_search_pdx_n_probe"
N_PROBE_ALL = 1_000_000   # >= clusters of any granule -> every cluster is probed (C6: clamp(1, clusters_total))
PDX_EVENTS = ("PDXSearchCount", "PDXSearchClustersTotal", "PDXSearchClustersProbed", "PDXSearchVectorsInProbedClusters",
              "PDXSearchFlatGranules")
V6_THRESHOLD = {"sift1m": 0.98, "glove100": 0.90}
V3_MIN_RECALL = 0.999   # id-recall and eps-recall of `pdx` at n_probe = all (ADSampling, cwida: recall loss < 0.005)
RSS_LIMIT = 10 * 2**30


class Validator:
    def __init__(self, machine, profile_name, dataset_id, queries=100, only=None, machine_busy=False):
        self.m = machine
        self.profile = machine.profile(profile_name)
        self.server = Server(machine, self.profile)
        self.client = Client(machine, self.profile)
        self.ds = Dataset(machine, cfg.dataset_spec(dataset_id))
        self.n = queries
        self.only = set(only) if only else None
        self.machine_busy = machine_busy
        self.settings = dict(BASE_SETTINGS, **(self.profile.get("required_settings") or {}))
        self.methods = set(self.profile.get("methods") or [])
        self.results = []
        self.out_dir = machine.runs_dir / "results" / "validate"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tag = f"validate_{profile_name}_{dataset_id}_{int(time.time())}"
        self.gt = None

    # --- helpers -----------------------------------------------------------------

    def record(self, name, status, detail):
        self.results.append({"check": name, "status": status, "detail": detail})
        print(f"[{status:7s}] {name}: {detail}", flush=True)

    def wanted(self, name):
        return self.only is None or name in self.only

    def sc(self, k=10, flt="none", **settings):
        return {"filter": flt, "k": k, "settings": dict(self.settings, **settings)}

    def ann_ids(self, sc, prefix):
        """One pass over the first n queries through clickhouse-connect; ids [n, k]."""
        ids = np.full((self.n, sc["k"]), -1, dtype=np.int64)
        for i in range(self.n):
            rows = self.client.rows(search_sql(self.ds, sc, self.ds.queries[i]),
                                    settings=dict(sc["settings"], query_id=f"{prefix}_{i}"))
            ids[i, : len(rows)] = [r[0] for r in rows]
        return ids

    def recall(self, ids, k, flt="none"):
        gt = self.gt[flt][: self.n]
        r, _ = recall_at_k(ids, gt, k)
        e, _ = recall_eps(ids, gt, self.ds, k)
        return r, e

    def explain(self, sc):
        return "\n".join(r[0] for r in self.client.rows("EXPLAIN indexes = 1 " + search_sql(self.ds, sc, self.ds.queries[0]),
                                                         settings=sc["settings"]))

    V8_MIN_ITERATIONS = 500   # p95/p99 of fewer samples are too noisy for a +-15 % / +-25 % check

    def measure(self, sc, prefix):
        """warmup (n queries) + one clickhouse-benchmark pass of max(n, 500) iterations over the n queries
        (the file is cycled, so every query is measured several times); server-side stats."""
        path = self.out_dir / f"{self.tag}_{sc['filter']}_k{sc['k']}.sql"
        if not path.exists():
            path.write_text("".join(search_sql(self.ds, sc, q, with_format_null=True) + "\n" for q in self.ds.queries[: self.n]))
        run_benchmark(self.profile["binary"], self.client.host, self.client.tcp_port, path, prefix + "_warm",
                      iterations=self.n, settings=dict(sc["settings"], log_queries=0))
        run_benchmark(self.profile["binary"], self.client.host, self.client.tcp_port, path, prefix,
                      iterations=max(self.n, self.V8_MIN_ITERATIONS), settings=dict(sc["settings"], log_queries=1))
        return metrics.query_log_stats(self.client, prefix)

    # --- checks ----------------------------------------------------------------------

    def v1(self):
        ids = run_exact(self.client, self.ds, "none", k=10, settings=dict(self.settings), n=self.n)
        r, _ = self.recall(ids, 10)
        self.record("V1 exact vs GT", "PASS" if r == 1.0 else "FAIL", f"recall@10 = {r:.4f} on {self.n} queries")

    def v2(self):
        nb = self.ds.neighbors
        if nb is None:
            self.record("V2 GT vs hdf5 neighbors", "SKIPPED", "dataset has no valid hdf5 neighbors")
            return
        gt = self.gt["none"]
        r, _ = recall_at_k(gt, nb, 100)
        e, _ = recall_eps(gt, nb, self.ds, 100)
        self.record("V2 GT vs hdf5 neighbors", "PASS" if r >= 0.99 and e >= 0.999 else "FAIL",
                    f"recall@100 = {r:.4f}, eps-recall = {e:.4f}")

    def v3(self):
        """V3: `pdx` (cwida IVF) with n_probe = all clusters is exact up to ADSampling: eps-recall >= 0.999
        and id-recall >= 0.999 (decision of 2026-11-30: the ADSampling pruner of cwida/PDX is probabilistic
        even when every cluster is probed - on SIFT-1M it deterministically drops 1 neighbour in ~1000 by
        +0.18 % of the 10-th distance, journal_ws_b3; the exact-pruning `pdx_bond` must give 1.0 in V4),
        and the events prove that every cluster was probed. On the same index V5 (pdx part): recall
        monotonic in n_probe (1, 4, 16, all), latency reported."""
        if "pdx" not in self.methods:
            self.record("V3 PDX n_probe=all", "SKIPPED", f"profile {self.profile['name']} has no IVF method `pdx` (S2 is brute-force)")
            return
        info = add_index(self.client, self.ds, "pdx", {}, 64)
        try:
            sc = self.sc(**{NP_SETTING: N_PROBE_ALL})
            prefix = f"{self.tag}_v3_all"
            ids = self.ann_ids(sc, prefix)
            r, e = self.recall(ids, 10)
            stats = metrics.query_log_stats(self.client, prefix)
            pe = stats["profile_events"]
            ev = {k: pe.get(k, 0) for k in PDX_EVENTS}
            all_probed = ev["PDXSearchClustersTotal"] > 0 and ev["PDXSearchClustersProbed"] == ev["PDXSearchClustersTotal"]
            all_vectors = ev["PDXSearchVectorsInProbedClusters"] == self.ds.rows * self.n
            ok = e >= V3_MIN_RECALL and r >= V3_MIN_RECALL and all_probed and all_vectors
            self.record("V3 PDX n_probe=all", "PASS" if ok else "FAIL",
                        f"recall@10 = {r:.4f} (>= {V3_MIN_RECALL}), eps-recall = {e:.4f} (>= {V3_MIN_RECALL}, ADSampling is probabilistic); "
                        f"clusters probed {ev['PDXSearchClustersProbed']} "
                        f"of {ev['PDXSearchClustersTotal']} ({ev['PDXSearchCount'] // max(self.n, 1)} granules/query, "
                        f"{ev['PDXSearchFlatGranules']} flat), vectors in probed clusters = rows x queries: {all_vectors}; "
                        f"p50 {stats['lat_p50_us'] / 1000:.1f} ms; index built in {info['build_wall_s']} s")
            if self.wanted("V5"):
                res = {}
                for n_probe in (1, 4, 16, N_PROBE_ALL):
                    pfx = f"{self.tag}_v5_np{n_probe}"
                    ids = self.ann_ids(self.sc(**{NP_SETTING: n_probe}), pfx)
                    st = metrics.query_log_stats(self.client, pfx)
                    res[n_probe] = (self.recall(ids, 10)[0], st["lat_p50_us"] / 1000, st["profile_events"].get("PDXSearchClustersProbed", 0) / self.n)
                keys = list(res)
                mono_r = all(res[b][0] >= res[a][0] - 0.005 for a, b in zip(keys, keys[1:]))
                mono_t = all(res[b][1] >= res[a][1] * 0.9 for a, b in zip(keys, keys[1:]))
                label = lambda n: "all" if n == N_PROBE_ALL else str(n)
                detail = ", ".join(f"n_probe={label(n)}: recall {v[0]:.4f}, p50 {v[1]:.1f} ms, probed/q {v[2]:.0f}" for n, v in res.items())
                status = "PASS" if mono_r else "FAIL"
                if mono_r and not mono_t:
                    status = "WARN"
                    detail += ("; latency not monotonic (background load?)" if self.machine_busy else "; latency not monotonic")
                self.record("V5 monotonic recall(n_probe)", status, detail + " (tolerance 0.005)")
        finally:
            drop_index(self.client, self.ds, quiet=True)

    def v4(self):
        """V4: the brute-force PDX method of the profile (pdx_s2 on S2; pdx_bond — own kernel with exact
        pruning — on S3) returns the exact top-k: recall@10 = 1.0."""
        method = "pdx_s2" if "pdx_s2" in self.methods else ("pdx_bond" if "pdx_bond" in self.methods else None)
        if method is None:
            self.record("V4 brute-force PDX recall", "SKIPPED", "profile has neither pdx_s2 nor pdx_bond")
            return
        info = add_index(self.client, self.ds, method, {}, 64)
        try:
            sc = self.sc()
            ids = self.ann_ids(sc, f"{self.tag}_v4")
            r, e = self.recall(ids, 10)
            stats = metrics.query_log_stats(self.client, f"{self.tag}_v4")
            pe = stats["profile_events"]
            extra = ""
            if method == "pdx_bond" and pe.get("PDXSearchScannedValues"):
                extra = (f", coords scanned {pe['PDXSearchScannedValues'] / (self.ds.rows * self.ds.dims * self.n):.3f} of all, "
                         f"pruned {pe.get('PDXSearchPrunedVectors', 0) / (self.ds.rows * self.n):.3f} of vectors, "
                         f"flat granules/q {pe.get('PDXSearchFlatGranules', 0) / self.n:.0f}")
            self.record(f"V4 {method} recall 1.0", "PASS" if r == 1.0 else "FAIL",
                        f"recall@10 = {r:.4f}, eps-recall = {e:.4f}, p50 {stats['lat_p50_us'] / 1000:.1f} ms, "
                        f"rescoring = {sc['settings'].get('vector_search_with_rescoring', 'default')}{extra}; index built in {info['build_wall_s']} s")
        finally:
            drop_index(self.client, self.ds, quiet=True)

    def hnsw_checks(self):
        """V5-V10 share one HNSW f32 index (build ~1.5 min on SIFT-1M)."""
        names = ["V5", "V6", "V7", "V8", "V9", "V10"]
        if not any(self.wanted(n) for n in names):
            return
        if "hnsw" not in self.methods:
            for n in names:
                self.record(n, "SKIPPED", "profile has no hnsw method")
            return
        info = add_index(self.client, self.ds, "hnsw", HNSW_PARAMS, 64)
        try:
            recalls = {}
            if self.wanted("V5") or self.wanted("V6"):
                for ef in (16, 64, 256):
                    ids = self.ann_ids(self.sc(**{EF_SETTING: ef}), f"{self.tag}_v5_ef{ef}")
                    recalls[ef] = self.recall(ids, 10)[0]
            if self.wanted("V5"):
                mono = all(recalls[b] >= recalls[a] - 0.005 for a, b in ((16, 64), (64, 256)))
                self.record("V5 monotonic recall(ef)", "PASS" if mono else "FAIL",
                            ", ".join(f"ef={ef}: {r:.4f}" for ef, r in recalls.items()) + " (tolerance 0.005)")
            if self.wanted("V6"):
                thr = V6_THRESHOLD.get(self.ds.id, 0.90)
                self.record("V6 hnsw f32 ef=256", "PASS" if recalls[256] >= thr else "FAIL", f"recall@10 = {recalls[256]:.4f} >= {thr}")
            if self.wanted("V7"):
                ann = self.explain(self.sc(**{EF_SETTING: 64}))
                exact = self.explain(self.sc(use_skip_indexes=0))
                ok_ann = INDEX_NAME in ann and "vector_similarity" in ann and "Granules" in ann
                ok_exact = INDEX_NAME not in exact and "vector_similarity" not in exact
                gran = [l.strip() for l in ann.splitlines() if "Granules" in l]
                self.record("V7 EXPLAIN indexes", "PASS" if ok_ann and ok_exact else "FAIL",
                            f"ANN shows {INDEX_NAME}: {ok_ann} ({gran[-1] if gran else '-'}); exact shows no index: {ok_exact}")
            if self.wanted("V8"):
                sc = self.sc(**{EF_SETTING: 64})
                a_ids = self.ann_ids(sc, f"{self.tag}_v8a_recall")
                a = self.measure(sc, f"{self.tag}_v8a")
                b_ids = self.ann_ids(sc, f"{self.tag}_v8b_recall")
                b = self.measure(sc, f"{self.tag}_v8b")
                same = np.array_equal(a_ids, b_ids)
                dev = {q: abs(a[q] - b[q]) / a[q] for q in ("lat_p50_us", "lat_p95_us", "lat_p99_us")}
                ok = same and dev["lat_p50_us"] <= 0.10 and dev["lat_p95_us"] <= 0.15 and dev["lat_p99_us"] <= 0.25
                self.record("V8 reproducibility", "PASS" if ok else "FAIL", ("[measured under build load] " if self.machine_busy else "") +
                            f"ids identical: {same}; {a['queries_finished']} queries/pass; p50 {a['lat_p50_us'] / 1000:.1f}/{b['lat_p50_us'] / 1000:.1f} ms ({dev['lat_p50_us']:.1%}, <=10%), "
                            f"p95 {dev['lat_p95_us']:.1%} (<=15%), p99 {dev['lat_p99_us']:.1%} (<=25%)")
            if self.wanted("V9"):
                mem = metrics.async_metrics(self.client, self.server.pid())
                rss = mem.get("MemoryResident")
                note = "" if self.ds.id == "openai500k" else "; threshold meant for openai500k + HNSW f32"
                if rss is None:
                    self.record("V9 RSS after warmup", "SKIPPED", "MemoryResident not available")
                else:
                    self.record("V9 RSS after warmup", "PASS" if rss < RSS_LIMIT else "FAIL",
                                f"server RSS = {rss / 2**30:.2f} GiB < 10 GiB (index cache {mem.get('VectorSimilarityIndexCacheBytes', 0) / 2**20:.0f} MB{note})")
            if self.wanted("V10"):
                bad = []
                for flt in ("sel50", "sel10", "sel1"):
                    nominal = {"sel50": 0.5, "sel10": 0.1, "sel1": 0.01}[flt]
                    meas = selectivity(self.client, self.ds, flt)
                    if abs(meas - nominal) > 0.005:
                        bad.append(f"{flt}: {meas:.4f}")
                self.record("V10 filter selectivity", "PASS" if not bad else "FAIL",
                            "all within 0.5 pp of nominal" if not bad else "outside 0.5 pp: " + ", ".join(bad))
                sc = self.sc(flt="sel10", vector_search_filter_strategy="prefilter", **{EF_SETTING: 64})
                text = self.explain(sc)
                prefix = f"{self.tag}_v10pre"
                self.client.rows(search_sql(self.ds, sc, self.ds.queries[0]), settings=dict(sc["settings"], query_id=f"{prefix}_0"))
                marks = metrics.query_log_stats(self.client, prefix)["profile_events"].get("SelectedMarks")
                granules = (self.ds.rows + 8191) // 8192
                no_index = INDEX_NAME not in text and "vector_similarity" not in text and (marks is None or marks >= granules)
                self.record("V10b prefilter bypasses index", "PASS" if no_index else "WARN",
                            f"EXPLAIN mentions {INDEX_NAME}: {INDEX_NAME in text}; SelectedMarks = {marks} of {granules} granules"
                            + ("" if no_index else " -> the index is still consulted with vector_search_filter_strategy = 'prefilter' on this binary"))
        finally:
            drop_index(self.client, self.ds, quiet=True)
        return info

    # --- driver --------------------------------------------------------------------------

    def run(self, keep_server=False):
        self.server.start()
        self.client._http = None
        t0 = time.time()
        try:
            self.client.check_settings(list(self.settings) + [EF_SETTING, "vector_search_filter_strategy", "use_skip_indexes"]
                                       + ([NP_SETTING] if "pdx" in self.methods else []))
            self.gt = {"none": compute_gt(self.client, self.ds, "none")[0]}
            drop_index(self.client, self.ds, quiet=True)
            for name, fn in (("V1", self.v1), ("V2", self.v2), ("V3", self.v3), ("V4", self.v4)):
                if self.wanted(name):
                    fn()
            self.hnsw_checks()
        finally:
            if not keep_server:
                self.server.stop()
        failed = [r for r in self.results if r["status"] == "FAIL"]
        report = {"profile": self.profile["name"], "binary_sha256": self.profile.get("sha256"), "dataset": self.ds.id,
                  "queries": self.n, "seconds": round(time.time() - t0), "results": self.results, "ok": not failed,
                  "machine_busy": self.machine_busy,
                  "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        path = self.out_dir / f"{self.tag}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=1)
        counts = {s: sum(1 for r in self.results if r["status"] == s) for s in ("PASS", "FAIL", "SKIPPED", "WARN")}
        print(f"\n[validate] {counts} in {report['seconds']} s -> {path}")
        return not failed


def run_all(machine, profile_name, dataset_id, queries=100, keep_server=False, only=None, machine_busy=False):
    return Validator(machine, profile_name, dataset_id, queries=queries, only=only,
                     machine_busy=machine_busy).run(keep_server=keep_server)
