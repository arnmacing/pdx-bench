"""Markdown summary tables (Russian) from an aggregated vbench run: scenarios.csv + runs.jsonl + canary.csv.
Usage: python summarize.py <run_dir> [<run_dir> ...]  -> prints markdown to stdout."""
import json
import sys
from pathlib import Path

import pandas as pd

ALL = 1_000_000


def point(r):
    if pd.isna(r.get("sweep_name")):
        return "—"
    v = int(r["sweep_value"])
    name = {"hnsw_candidate_list_size_for_search": "ef", "vector_search_pdx_n_probe": "n_probe"}.get(r["sweep_name"], r["sweep_name"])
    if name == "n_probe" and v >= ALL:
        return "n_probe = all"
    return f"{name} = {v}"


def ms(us):
    return "—" if pd.isna(us) else f"{us / 1000:.2f}"


def rng(r, c):
    lo, hi = r.get(c + "_min"), r.get(c + "_max")
    if pd.isna(lo) or pd.isna(hi):
        return ms(r[c])
    return f"{ms(r[c])} ({ms(lo)}–{ms(hi)})"


def f4(x):
    return "—" if pd.isna(x) else f"{x:.4f}"


def f3(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def latency_table(scen, ds, k):
    df = scen[(scen.dataset == ds) & (scen.k == k) & (scen.ablation.fillna("{}") == "{}")].copy()
    order = {"exact": 0, "hnsw": 1, "hnsw_bf16": 2, "pdx": 3, "pdx_scalar": 4, "pdx_bond": 5}
    df["o"] = df.method.map(order).fillna(9)
    df = df.sort_values(["o", "sweep_value"])
    out = [f"| Метод | точка | recall@{k} | ε-recall | p50, мс (min–max по R) | p95, мс | p99, мс | QPS@1 | load avg | ядра |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        kern = r.get("pdx_kernels")
        out.append(f"| {r.method} | {point(r)} | {f4(r.recall_mean)} | {f4(r.recall_eps)} | {rng(r, 'lat_p50_us')} | {ms(r.lat_p95_us)} | "
                   f"{ms(r.lat_p99_us)} | {r.qps:.1f} | {r.load_avg_1m:.1f} | {kern if isinstance(kern, str) else '—'} |")
    return "\n".join(out)


def explain_table(scen, ds, k=10):
    df = scen[(scen.dataset == ds) & (scen.k == k) & (scen.kind.isin(["pdx", "pdx_scalar", "pdx_bond"]))].copy()
    df = df.sort_values(["method", "ablation", "sweep_value"])
    out = ["| Метод | точка | bound | ядра | кластеров/гранулу | доля кластеров | доля векторов в просм. | кандидатов/q | tightenings/q | seeded/q | SelectedMarks/q | read_rows/q | coords_fraction | pruned_fraction | p50, мс | recall |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        abl = json.loads(r.ablation) if isinstance(r.ablation, str) else {}
        bound = abl.get("vector_search_pdx_shared_pruning_bound", 1)
        g = lambda c, f="{:.3g}": ("—" if (c not in r or pd.isna(r[c])) else f.format(r[c]))
        out.append(f"| {r.method} | {point(r)} | {bound} | {r.pdx_kernels if isinstance(r.pdx_kernels, str) else '—'} | {g('clusters_probed_per_query', '{:.1f}')} | "
                   f"{g('probed_fraction', '{:.4f}')} | {g('vectors_in_probed_fraction', '{:.4f}')} | {g('candidates_per_query', '{:.1f}')} | "
                   f"{g('bound_tightenings_per_query', '{:.2f}')} | {g('bound_seeded_per_query', '{:.2f}')} | {g('selected_marks_per_query', '{:.1f}')} | "
                   f"{g('read_rows_per_query', '{:.0f}')} | {g('coords_fraction', '{:.3f}')} | {g('pruned_fraction', '{:.4f}')} | {ms(r.lat_p50_us)} | {f4(r.recall_mean)} |")
    return "\n".join(out)


def index_table(scen, run_dir):
    df = scen[scen.kind != "exact"]
    out = ["| Датасет | индекс | GRANULARITY | построение, с (wall) | part_log, с | пик RAM мутации, МБ | сжатый / несжатый, МБ | % колонки (сж.) | в кэше после прогрева, МБ | cold p50, мс |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for _, r in df.iterrows():
        key = (r.dataset, r.block)
        if key in seen:
            continue
        seen.add(key)
        g = df[df.block == r.block]
        info = {}
        p = Path(run_dir) / "index" / f"{r.block}.json"
        if p.exists():
            info = json.load(open(p))
        reused = info.get("reused_from_block")
        name = r.method + (f" (индекс блока {reused})" if reused else "")
        out.append(f"| {r.dataset} | {name} | {int(r.granularity)} | {r.index_build_wall_s:.1f} | {r.index_part_log_ms / 1000:.1f} | "
                   f"{r.index_peak_memory_bytes / 2**20:.0f} | {r.index_compressed_bytes / 2**20:.0f} / {r.index_uncompressed_bytes / 2**20:.0f} | "
                   f"{100 * r.index_to_column_ratio:.0f} | {g.vsi_cache_bytes.max() / 2**20:.0f} | {ms(r.cold_p50_us)} |")
    return "\n".join(out)


def pair_table(scen, ds, k=10):
    """shared bound on/off and auto/scalar pairs on the same index."""
    df = scen[(scen.dataset == ds) & (scen.k == k)]
    out = ["| Сравнение | точка | p50 base, мс | p50 variant, мс | Δ p50 | p95 base | p95 variant | recall base | recall variant | read_rows/q base | variant |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(label, b, v, pt):
        out.append(f"| {label} | {pt} | {ms(b.lat_p50_us)} | {ms(v.lat_p50_us)} | {v.lat_p50_us / b.lat_p50_us - 1:+.1%} | {ms(b.lat_p95_us)} | {ms(v.lat_p95_us)} | "
                   f"{f4(b.recall_mean)} | {f4(v.recall_mean)} | {b.read_rows_per_query:.0f} | {v.read_rows_per_query:.0f} |")
    base = df[(df.method == "pdx") & (df.ablation.fillna("{}") == "{}")]
    nob = df[df.method == "pdx_nobound"]
    for _, v in nob.iterrows():
        b = base[base.sweep_value == v.sweep_value]
        if len(b):
            row("shared bound 1 → 0", b.iloc[0], v, point(v))
    sc = df[df.method == "pdx_scalar"]
    for _, v in sc.iterrows():
        b = base[base.sweep_value == v.sweep_value]
        if len(b):
            row("kernels auto → scalar", b.iloc[0], v, point(v))
    return "\n".join(out)


def main():
    for run_dir in sys.argv[1:]:
        run_dir = Path(run_dir)
        scen = pd.read_csv(run_dir / "scenarios.csv")
        meta = json.load(open(run_dir / "run_meta.json"))
        print(f"## {run_dir.name}: {meta['scenarios']} сценариев, бинарь {meta['binary_sha256'][:12]}…, старт {meta['started']}, load при старте {meta['load_avg_at_start']}\n")
        print("### Индексы\n")
        print(index_table(scen, run_dir) + "\n")
        for ds in scen.dataset.unique():
            for k in sorted(scen.k.unique()):
                print(f"### {ds}, k = {int(k)}\n")
                print(latency_table(scen, ds, int(k)) + "\n")
            print(f"### {ds}: объяснительные метрики PDX (k = 10)\n")
            print(explain_table(scen, ds) + "\n")
            print(f"### {ds}: пары на одном индексе (k = 10)\n")
            print(pair_table(scen, ds) + "\n")
            if 100 in set(scen.k.unique()):
                print(f"### {ds}: пары на одном индексе (k = 100)\n")
                print(pair_table(scen, ds, 100) + "\n")
        can = pd.read_csv(run_dir / "canary.csv") if (run_dir / "canary.csv").exists() else None
        if can is not None:
            print("### Канарейка\n")
            print("| " + " | ".join(can.columns) + " |")
            print("|" + "---|" * len(can.columns))
            for _, r in can.iterrows():
                print("| " + " | ".join(str(v) for v in r.values) + " |")
            print()


if __name__ == "__main__":
    main()
