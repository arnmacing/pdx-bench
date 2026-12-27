"""Expand an experiment YAML into the list of scenarios (scenarios.tsv).

A scenario = dataset x method block x index variant (granularity) x k x filter
(x filter strategy x fetch multiplier for ANN) x sweep point x ablation point
(x concurrency in throughput mode). Scenario ids are deterministic (readable prefix
+ short hash of the parameters), so a second `vbench run` can skip finished ones.
Inside one index block the sweep order is shuffled with a fixed seed (thermal drift
should not correlate with the parameter value)."""

import hashlib
import json
import random

from .config import ConfigError
from .schema import FILTERS, filter_predicate

# Block keys that are not index parameters.
BLOCK_META_KEYS = {"kind", "settings", "sweep", "ablation", "granularity", "description"}
# Short names for sweep/ablation settings in scenario ids.
SHORT_NAMES = {
    "hnsw_candidate_list_size_for_search": "ef",
    "vector_search_pdx_n_probe": "np",
    "vector_search_pdx_shared_pruning_bound": "bound",
    "vector_search_pdx_kernels": "simd",
    "vector_search_index_fetch_multiplier": "mult",
}
# pk*: ranges of the primary key (ORDER BY id), 100k / 10k rows = 10 % / 1 % of SIFT-1M, 8.4 % / 0.84 % of GloVe-100
SELECTIVITY_NOMINAL = {"none": 1.0, "sel50": 0.5, "sel10": 0.1, "sel1": 0.01, "pk10": 0.1, "pk1": 0.01}
EXACT_KINDS = {"exact"}
# `pdx_scalar` is the cwida IVF index of `pdx` (identical DDL, the index is reused) queried with
# vector_search_pdx_kernels = 'scalar' (C9: scalar distance kernels, auto-vectorisation off). The runner
# issues SYSTEM DROP VECTOR SIMILARITY INDEX CACHE whenever the kernel variant of consecutive scenarios
# changes (the variant is bound to the cached granule) and records PDXSearchKernelVariantMismatch.
ANN_KINDS = {"hnsw", "pdx_s2", "pdx", "pdx_scalar", "pdx_bond"}
PDX_KINDS = {"pdx", "pdx_scalar"}
KERNELS_SETTING = "vector_search_pdx_kernels"  # `kernel_switch: false` in the YAML: the binary has no such setting


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _product(options):
    """{name: [values]} -> list of {name: value} dicts (cartesian product, YAML order)."""
    points = [{}]
    for name, values in options.items():
        points = [dict(p, **{name: v}) for p in points for v in _as_list(values)]
    return points


def _short(name, value):
    s = SHORT_NAMES.get(name, name.split("_")[-1])
    return f"{s}{value}"


def scenario_hash(sc):
    keys = ["dataset", "method", "kind", "granularity", "index_params", "k", "filter", "filter_strategy",
            "fetch_multiplier", "search_params", "ablation", "settings", "mode", "concurrency"]
    text = json.dumps({key: sc.get(key) for key in keys}, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:6]


def scenario_id(sc):
    parts = [sc["dataset"], sc["method"]]
    if sc["granularity"] is not None:
        parts.append(f"g{sc['granularity']}")
    parts.append(f"k{sc['k']}")
    parts.append(sc["filter"])
    if sc["filter_strategy"]:
        parts.append(f"{sc['filter_strategy']}x{sc['fetch_multiplier']}")
    parts += [_short(n, v) for n, v in sc["search_params"].items()]
    parts += [_short(n, v) for n, v in sc["ablation"].items()]
    if sc["mode"] == "throughput":
        parts.append(f"c{sc['concurrency']}")
    parts.append(scenario_hash(sc))
    return "_".join(str(p) for p in parts)


def expand(exp, required_settings=None):
    """Experiment YAML (dict) -> list of scenario dicts in execution order.
    required_settings (profile) are applied to every query; a conflicting value in the YAML
    is an error, not a silent override."""
    datasets = _as_list(exp["datasets"])
    ks = [int(k) for k in _as_list(exp.get("k", [10]))]
    filters = _as_list(exp.get("filters", ["none"]))
    for f in filters:
        if f not in FILTERS:
            raise ConfigError(f"unknown filter '{f}'")
    strategies = _as_list(exp.get("filter_strategies", ["postfilter"]))
    multipliers = [int(m) for m in _as_list(exp.get("fetch_multipliers", [1]))]
    base_settings = dict(exp.get("settings") or {})
    for name, value in (required_settings or {}).items():
        if name in base_settings and base_settings[name] != value:
            raise ConfigError(f"setting {name} = {base_settings[name]} in the YAML conflicts with the profile's "
                              f"required_settings ({value})")
        base_settings[name] = value
    seed = int(exp.get("seed", 0))
    thr = exp.get("throughput")
    mode = "throughput" if thr else "latency"
    concurrencies = [int(c) for c in _as_list(thr["concurrency"])] if thr else [1]
    settings_by_conc = (thr or {}).get("settings_by_concurrency") or {}

    scenarios = []
    for dataset in datasets:
        for method, block in (exp.get("methods") or {}).items():
            block = dict(block or {})
            kind = block.get("kind", method)
            if kind not in EXACT_KINDS | ANN_KINDS:
                raise ConfigError(f"method '{method}': unknown kind '{kind}'")
            is_ann = kind in ANN_KINDS
            index_params = {k: v for k, v in block.items() if k not in BLOCK_META_KEYS}
            method_settings = dict(block.get("settings") or {})
            granularities = _as_list(block.get("granularity", 64)) if is_ann else [None]
            for gran in granularities:
                block_id = f"{dataset}_{method}" + (f"_g{gran}" if gran is not None else "")
                block_scenarios = []
                for k in ks:
                    for flt in filters:
                        # filter strategy / multiplier only matter for ANN with a real filter
                        fs = [(s, m) for s in strategies for m in multipliers] if (is_ann and flt != "none") else [(None, None)]
                        for strategy, mult in fs:
                            for sweep in _product(block.get("sweep") or {}):
                                for abl in _product(block.get("ablation") or {}):
                                    for conc in concurrencies:
                                        settings = dict(base_settings)
                                        settings.update(method_settings)
                                        if not is_ann:
                                            settings["use_skip_indexes"] = 0
                                        if kind == "pdx_scalar":
                                            settings[KERNELS_SETTING] = "scalar"
                                        elif kind == "pdx" and exp.get("kernel_switch", True):
                                            settings.setdefault(KERNELS_SETTING, "auto")
                                        if strategy:
                                            settings["vector_search_filter_strategy"] = strategy
                                            settings["vector_search_index_fetch_multiplier"] = mult
                                        settings.update(sweep)
                                        settings.update(abl)
                                        settings.update(settings_by_conc.get(conc) or settings_by_conc.get(str(conc)) or {})
                                        sc = {
                                            "dataset": dataset, "method": method, "kind": kind, "block": block_id,
                                            "granularity": gran, "index_params": index_params,
                                            "k": k, "filter": flt, "filter_predicate": filter_predicate(flt),
                                            "selectivity_nominal": SELECTIVITY_NOMINAL[flt],
                                            "filter_strategy": strategy, "fetch_multiplier": mult,
                                            "search_params": sweep, "ablation": abl, "settings": settings,
                                            "mode": mode, "concurrency": conc,
                                        }
                                        sc["scenario_id"] = scenario_id(sc)
                                        block_scenarios.append(sc)
                # seeded shuffle of the sweep order inside the index block
                rng = random.Random(f"{seed}:{block_id}")
                rng.shuffle(block_scenarios)
                scenarios.extend(block_scenarios)
    ids = [s["scenario_id"] for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ConfigError("duplicate scenario ids (identical scenarios in the YAML?)")
    for i, s in enumerate(scenarios):
        s["order"] = i
    return scenarios


TSV_COLUMNS = ["order", "scenario_id", "block", "dataset", "method", "kind", "granularity", "k", "filter",
               "filter_strategy", "fetch_multiplier", "search_params", "ablation", "mode", "concurrency",
               "index_params", "settings"]


def write_tsv(scenarios, path):
    with open(path, "w") as f:
        f.write("\t".join(TSV_COLUMNS) + "\n")
        for s in scenarios:
            row = []
            for c in TSV_COLUMNS:
                v = s[c]
                if isinstance(v, dict):
                    v = json.dumps(v, sort_keys=True)
                row.append("" if v is None else str(v))
            f.write("\t".join(row) + "\n")


def all_setting_names(exp, profile):
    """Every ClickHouse setting the experiment can touch (for the fail-close check)."""
    names = set(exp.get("settings") or {})
    names.update(profile.get("required_settings") or {})
    for method, block in (exp.get("methods") or {}).items():
        block = block or {}
        if block.get("kind", method) in PDX_KINDS and exp.get("kernel_switch", True):
            names.add(KERNELS_SETTING)
        names.update(block.get("settings") or {})
        names.update(block.get("sweep") or {})
        names.update(block.get("ablation") or {})
    thr = exp.get("throughput") or {}
    for s in (thr.get("settings_by_concurrency") or {}).values():
        names.update(s or {})
    if exp.get("filters") and any(f != "none" for f in _as_list(exp["filters"])):
        names.update(["vector_search_filter_strategy", "vector_search_index_fetch_multiplier"])
    return sorted(names)
