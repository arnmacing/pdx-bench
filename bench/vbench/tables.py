"""LaTeX tables (booktabs tabular, no table environment) from an aggregated run
-> report/tables/*.tex: tab_env, tab_datasets, tab_index, tab_latency_<ds>.
Numbers: median over repetitions with (min–max), recall as mean."""

from pathlib import Path

import pandas as pd

from . import aggregate
from .config import BENCH_DIR, load_datasets

SWEEP_LABEL = {"hnsw_candidate_list_size_for_search": "ef", "vector_search_pdx_n_probe": "n_probe"}


def fmt_ms(us):
    return "--" if pd.isna(us) else f"{us / 1000:.2f}"


def fmt_ms_range(med, lo, hi):
    if pd.isna(med):
        return "--"
    if pd.isna(lo) or pd.isna(hi) or (lo == hi == med):
        return fmt_ms(med)
    return f"{fmt_ms(med)} ({fmt_ms(lo)}--{fmt_ms(hi)})"


def fmt_mb(b):
    return "--" if pd.isna(b) else f"{b / 2**20:.0f}"


def fmt_gb(b):
    return "--" if pd.isna(b) else f"{b / 2**30:.2f}"


def write_tex(df, out_dir, name, column_format=None, escape=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.tex"
    text = df.to_latex(index=False, escape=escape, column_format=column_format or "l" * len(df.columns), na_rep="--")
    path.write_text(text)
    print(f"[tables] {path}")
    return path


def tab_env(meta, out_dir):
    env = meta.get("env_snapshot") or {}
    mach, tool, binary = env.get("machine", {}), env.get("toolchain", {}), env.get("clickhouse_binary", {})
    bo = meta.get("build_options", {})
    rows = [
        ("CPU", f"{mach.get('cpu', '')} ({mach.get('logical_cpus', '?')} cores" + (f", {mach['perf_cores']}P+{mach['eff_cores']}E" if mach.get("perf_cores") else "") + ")"),
        ("RAM", f"{int(mach['mem_bytes']) / 2**30:.0f} GiB" if mach.get("mem_bytes") else "--"),
        ("OS", mach.get("os", "--")),
        ("Compiler", (tool.get("cxx_version") or bo.get("CXX_COMPILER") or "--")),
        ("ClickHouse", f"{meta.get('binary_version', '--')} ({bo.get('BUILD_TYPE', '?')}), git {str(meta.get('git_hash') or '')[:10]}"),
        ("Binary sha256", str(meta.get("binary_sha256", ""))[:16] + "..."),
        ("Profile", f"{meta.get('profile')}: {meta.get('machine_config', {}).get('profiles', {}).get(meta.get('profile'), {}).get('description', '')}"),
        ("Python", tool.get("python", "--")),
        ("Protocol", f"Q = {meta['protocol']['queries']}, R = {meta['protocol']['repeats']}, warmup {meta['protocol']['warmup']}, cold {meta['protocol']['cold_queries']}"),
    ]
    df = pd.DataFrame(rows, columns=["Parameter", "Value"])
    return write_tex(df, out_dir, "tab_env", "lp{10cm}")


def tab_datasets(scen, out_dir):
    specs = load_datasets()
    rows = []
    for ds, g in scen.groupby("dataset", sort=False):
        spec = specs.get(ds, {})
        r = g.iloc[0]
        rows.append({"Dataset": ds, "Rows": f"{int(r['rows']):,}", "Dims": int(r["dims"]),
                     "Metric": r["metric"], "Queries": int(r["queries"]), "Source": spec.get("url") or spec.get("repo", "--"),
                     "Column vec, MB (compressed / raw)": f"{fmt_mb(g['vec_compressed_bytes'].max())} / {fmt_mb(g['vec_uncompressed_bytes'].max())}"})
    return write_tex(pd.DataFrame(rows), out_dir, "tab_datasets", "lrrlrlp{4cm}")


def tab_index(scen, out_dir):
    df = scen[scen["kind"] != "exact"]
    rows = []
    for (ds, method, gran), g in df.groupby(["dataset", "method", "granularity"], sort=False):
        r = g.iloc[0]
        rows.append({"Dataset": ds, "Index": method, "GRANULARITY": int(gran),
                     "Build, s": f"{r['index_build_wall_s']:.1f}" if pd.notna(r["index_build_wall_s"]) else "--",
                     "Peak build RAM, MB": fmt_mb(r["index_peak_memory_bytes"]),
                     "Size, MB (compressed / raw)": f"{fmt_mb(r['index_compressed_bytes'])} / {fmt_mb(r['index_uncompressed_bytes'])}",
                     "% of column": f"{100 * r['index_to_column_ratio']:.0f}" if pd.notna(r["index_to_column_ratio"]) else "--",
                     "In cache after warmup, MB": fmt_mb(g["vsi_cache_bytes"].max())})
    return write_tex(pd.DataFrame(rows), out_dir, "tab_index", "llrrrrrr")


def tab_latency(scen, ds, out_dir):
    df = scen[(scen["dataset"] == ds) & (scen["mode"] == "latency") & (scen["filter"] == "none")]
    df = df[df["ablation"].fillna("{}") == "{}"].sort_values(["k", "method", "sweep_value"])
    thr = scen[(scen["dataset"] == ds) & (scen["mode"] == "throughput")]
    rows = []
    for _, r in df.iterrows():
        if pd.notna(r["sweep_name"]):
            val = "all" if (r.get("probed_fraction") is not None and pd.notna(r.get("probed_fraction")) and r["probed_fraction"] >= 0.999) else str(int(r["sweep_value"]))
            point = f"{SWEEP_LABEL.get(r['sweep_name'], r['sweep_name'])} = {val}"
        else:
            point = "--"
        same = thr[(thr["method"] == r["method"]) & (thr["k"] == r["k"]) & (thr["sweep_value"].fillna(-1) == (r["sweep_value"] if pd.notna(r["sweep_value"]) else -1))]
        qps1 = same[same["concurrency"] == 1]["qps"]
        qps8 = same[same["concurrency"] == 8]["qps"]
        rows.append({"Method": r["method"], "Point": point, "k": int(r["k"]),
                     f"Recall@k": f"{r['recall_mean']:.4f}" if pd.notna(r["recall_mean"]) else "--",
                     "p50, ms": fmt_ms_range(r["lat_p50_us"], r.get("lat_p50_us_min"), r.get("lat_p50_us_max")),
                     "p95, ms": fmt_ms_range(r["lat_p95_us"], r.get("lat_p95_us_min"), r.get("lat_p95_us_max")),
                     "p99, ms": fmt_ms_range(r["lat_p99_us"], r.get("lat_p99_us_min"), r.get("lat_p99_us_max")),
                     "QPS@1": f"{r['qps']:.1f}" if pd.isna(qps1.median()) else f"{qps1.median():.1f}",
                     "QPS@8": f"{qps8.median():.1f}" if len(qps8) else "--",
                     "Query RAM, MB": fmt_mb(r["mem_max_bytes"])})
    return write_tex(pd.DataFrame(rows), out_dir, f"tab_latency_{ds}", "llrrrrrrrr")


def tables_all(run_dir, out_dir=None):
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else BENCH_DIR / "report" / "tables"
    scen = aggregate.load_scenarios(run_dir)
    meta = aggregate.load_meta(run_dir)
    paths = [tab_env(meta, out_dir), tab_datasets(scen, out_dir), tab_index(scen, out_dir)]
    for ds in scen["dataset"].unique():
        paths.append(tab_latency(scen, ds, out_dir))
    return paths


def check_latex(paths, work_dir):
    """Compile every table in a minimal document with xelatex if available (else syntax only:
    balanced environments)."""
    import shutil
    import subprocess

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(f"\\section*{{{p.stem.replace('_', ' ')}}}\n\\input{{{p.resolve()}}}" for p in paths)
    doc = ("\\documentclass{article}\\usepackage{booktabs}\\usepackage[margin=1cm,landscape]{geometry}"
           "\\usepackage{fontspec}\\begin{document}\\small\n" + body + "\n\\end{document}\n")
    (work_dir / "tables_check.tex").write_text(doc)
    xelatex = shutil.which("xelatex") or ("/Library/TeX/texbin/xelatex" if Path("/Library/TeX/texbin/xelatex").exists() else None)
    if not xelatex:
        for p in paths:
            t = p.read_text()
            assert t.count("\\begin{tabular}") == t.count("\\end{tabular}") == 1, p
        print("[tables] xelatex not found, syntax check only: OK")
        return None
    res = subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", "tables_check.tex"],
                         cwd=work_dir, capture_output=True, text=True, timeout=300)
    pdf = work_dir / "tables_check.pdf"
    if res.returncode != 0 or not pdf.exists():
        raise RuntimeError("xelatex failed:\n" + res.stdout[-3000:])
    print(f"[tables] compiled {work_dir / 'tables_check.pdf'}")
    return work_dir / "tables_check.pdf"
