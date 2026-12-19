"""Stage-5 figures (WS-D, local runs on SIFT-1M and GloVe-100), same style as plots.py:

  fig_bound        p50 and rows read per query vs n_probe, shared pruning bound on / off (stage5_ablations_s3)
  fig_simd         p50 and index-search time per query vs n_probe, kernels auto / scalar (stage5_ablations_s3)
  fig_granularity  Recall@10 vs p50 for pdx GRANULARITY 4 / 16 / 64 (stage5_ablations_s3)
  fig_hnsw_k100    Recall@100 vs p50: hnsw ef 128..1024 (stage5_hnsw_k100_s3) and pdx k = 100 (stage3_main_s3)
  fig_throughput   QPS vs concurrency 1 / 4 / 8 (stage5_throughput_s3)

python -m vbench.plots_stage5 --out report/figures_stage5
"""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator

from . import config as cfg
from .plots import GRAY, color, plt, save

DATASETS = ["sift1m", "glove100"]
NP_ALL = 1000000


def load(machine, run_id):
    return pd.read_csv(machine.runs_dir / "results" / run_id / "scenarios.csv")


def np_axis(ax, values):
    xs = sorted(values)
    ax.set_xscale("log", base=2)
    ax.set_xticks([v if v != NP_ALL else 256 for v in xs])
    ax.set_xticklabels(["all" if v == NP_ALL else str(int(v)) for v in xs])
    ax.set_xlabel("n_probe (clusters per granule)")


def plain_log_y(ax):
    """Log Y with plain numbers (2, 3, 6, 10) instead of 2x10^0."""
    ax.set_yscale("log")
    f = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(f)
    ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
    ax.yaxis.set_minor_formatter(f)


def xpos(v):
    return 256 if v == NP_ALL else v


def pair_figure(abl, variants, top, bottom, name, title, out):
    """2 x 2 small multiples: columns = datasets, rows = (top metric, bottom metric) vs n_probe."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="col")
    for j, ds in enumerate(DATASETS):
        for i, (col, ylabel, scale, logy) in enumerate((top, bottom)):
            ax = axes[i][j]
            for method, lab, col_, ls in variants:
                g = abl[(abl["dataset"] == ds) & (abl["method"] == method)].sort_values("sweep_value")
                if g.empty:
                    continue
                ax.plot([xpos(v) for v in g["sweep_value"]], g[col] * scale, ls, color=col_, label=lab,
                        markeredgecolor="white")
                if col == "lat_p50_us":
                    ax.fill_between([xpos(v) for v in g["sweep_value"]], g["lat_p50_us_min"] * scale,
                                    g["lat_p50_us_max"] * scale, color=col_, alpha=0.15, linewidth=0)
            if logy:
                plain_log_y(ax)
            ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(ds)
            if i == 1:
                np_axis(ax, abl[abl["dataset"] == ds]["sweep_value"].unique())
            ax.legend(loc="upper left" if i == 0 else "center right", fontsize=8)
    fig.suptitle(title, fontsize=10)
    save(fig, out, name)


def fig_bound(abl, out):
    pair_figure(abl, [("pdx", "bound on (default)", color("pdx"), "-o"),
                      ("pdx_nobound", "bound off", GRAY, "--s")],
                ("lat_p50_us", "p50 latency, ms (log)", 1e-3, True),
                ("read_rows_per_query", "rows read per query, thousands", 1e-3, False),
                "fig_bound", "Shared pruning bound on / off (GRANULARITY 64, k = 10; band = min-max of 3 reps)", out)


def fig_simd(abl, out):
    abl = abl.copy()
    abl["index_ms_per_query"] = abl["pe_FilteringMarksWithSecondaryKeysMicroseconds"] / abl["queries"] / 1000
    pair_figure(abl, [("pdx", "SIMD (auto)", color("pdx"), "-o"),
                      ("pdx_scalar", "scalar kernels", color("pdx_scalar"), "--s")],
                ("lat_p50_us", "p50 latency, ms (log)", 1e-3, True),
                ("index_ms_per_query", "index search time per query, ms (log)", 1, True),
                "fig_simd", "Distance kernels: SIMD vs scalar (GRANULARITY 64, k = 10)", out)


def fig_granularity(abl, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    shades = {4: "#b3a9f0", 16: "#8a7be3", 64: color("pdx")}
    for ax, ds in zip(axes, DATASETS):
        for gran in (64, 16, 4):
            g = abl[(abl["dataset"] == ds) & (abl["kind"] == "pdx") & (abl["granularity"] == gran)
                    & abl["method"].isin(["pdx", "pdx_gran"])].sort_values("sweep_value")
            ax.plot(g["recall_mean"], g["lat_p50_us"] / 1000, "-o", color=shades[gran], label=f"GRANULARITY {gran}",
                    markeredgecolor="white")
            for _, r in g.iterrows():
                if r["sweep_value"] in (4, 16, 64, NP_ALL):
                    ax.annotate("all" if r["sweep_value"] == NP_ALL else str(int(r["sweep_value"])),
                                (r["recall_mean"], r["lat_p50_us"] / 1000), textcoords="offset points",
                                xytext=(4, 3), fontsize=7, color="#52514e")
        plain_log_y(ax)
        ax.set_xlabel("Recall@10")
        ax.set_ylabel("p50 latency, ms (log)")
        ax.set_title(ds)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("pdx GRANULARITY 4 / 16 / 64: Recall@10 vs p50 (labels = n_probe)", fontsize=10)
    save(fig, out, "fig_granularity")


def fig_hnsw_k100(k100, main, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, ds in zip(axes, DATASETS):
        h = k100[k100["dataset"] == ds].sort_values("sweep_value")
        p = main[(main["dataset"] == ds) & (main["k"] == 100) & (main["method"] == "pdx")].sort_values("sweep_value")
        ax.plot(h["recall_mean"], h["lat_p50_us"] / 1000, "-o", color=color("hnsw"), label="hnsw f32 (ef 128..1024)",
                markeredgecolor="white")
        for _, r in h.iterrows():
            ax.annotate(f"ef={int(r['sweep_value'])}", (r["recall_mean"], r["lat_p50_us"] / 1000),
                        textcoords="offset points", xytext=(4, 3), fontsize=7, color="#52514e")
        ax.plot(p["recall_mean"], p["lat_p50_us"] / 1000, "-o", color=color("pdx"), label="pdx (stage 3 run)",
                markeredgecolor="white")
        for _, r in p.iterrows():
            if r["sweep_value"] in (16, 64, NP_ALL):
                ax.annotate("n_probe=" + ("all" if r["sweep_value"] == NP_ALL else str(int(r["sweep_value"]))),
                            (r["recall_mean"], r["lat_p50_us"] / 1000), textcoords="offset points",
                            xytext=(4, -9), fontsize=7, color="#52514e")
        plain_log_y(ax)
        ax.set_xlabel("Recall@100")
        ax.set_ylabel("p50 latency, ms (log)")
        ax.set_title(ds)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("k = 100: hnsw with ef >= k vs pdx (GRANULARITY 64)", fontsize=10)
    save(fig, out, "fig_hnsw_k100")


def fig_throughput(thr, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    styles = {"hnsw": ["-o", "--o", ":o"], "pdx": ["-s", "--s"]}
    for ax, ds in zip(axes, DATASETS):
        d = thr[thr["dataset"] == ds]
        for method in ("hnsw", "pdx", "exact"):
            g = d[d["method"] == method]
            points = sorted(g["sweep_value"].dropna().unique()) if g["sweep_value"].notna().any() else [None]
            for i, sv in enumerate(points):
                s = (g if sv is None else g[g["sweep_value"] == sv]).sort_values("concurrency")
                name = {"hnsw": f"hnsw ef={int(sv)}" if sv is not None else "hnsw",
                        "pdx": f"pdx n_probe={int(sv)}" if sv is not None else "pdx", "exact": "exact"}[method]
                ls = styles.get(method, ["-D"])[i % len(styles.get(method, ["-D"]))]
                ax.plot(s["concurrency"], s["qps"], ls, color=color(method), label=name, markeredgecolor="white")
                ax.vlines(s["concurrency"], s["qps_min"], s["qps_max"], color=color(method), linewidth=1, alpha=0.6)
        plain_log_y(ax)
        ax.set_xticks([1, 4, 8])
        ax.set_xlabel("concurrent clients (max_threads = 8 each)")
        ax.set_ylabel("QPS (log)")
        ax.set_title(ds)
        ax.legend(loc="lower right", fontsize=7, ncol=2)
    fig.suptitle("Throughput, 30 s per repetition, 3 reps (bar = min-max)", fontsize=10)
    save(fig, out, "fig_throughput")


def fig_bound_granules(abl, bnd, out):
    """Relative p50 change from the shared bound (on / off - 1) by configuration: GRANULARITY 64 with 8 and 1 threads,
    GRANULARITY 16 and 4 with 8 threads; granules per part in the labels."""
    gran = {"sift1m": {64: 2, 16: 8, 4: 31}, "glove100": {64: 3, 16: 10, 4: 37}}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        cases = [("G64, 8 потоков", abl, "pdx", "pdx_nobound", 64), ("G64, 1 поток", bnd, "pdx_t1", "pdx_t1_nobound", 64),
                 ("G16, 8 потоков", bnd, "pdx_gran", "pdx_gran_nobound", 16), ("G4, 8 потоков", bnd, "pdx_gran", "pdx_gran_nobound", 4)]
        for j, npv in enumerate((16, 64)):
            vals, labels = [], []
            for name, df, on, off, g in cases:
                d = df[(df["dataset"] == ds) & (df["granularity"] == g) & (df["sweep_value"] == npv)]
                a, b = d[d["method"] == on]["lat_p50_us"], d[d["method"] == off]["lat_p50_us"]
                vals.append((a.iloc[0] / b.iloc[0] - 1) * 100 if len(a) and len(b) else float("nan"))
                labels.append(f"{name}\n({gran[ds][g]} гран.)")
            x = [i + (j - 0.5) * 0.38 for i in range(len(cases))]
            ax.bar(x, vals, width=0.36, color=color("pdx") if j else "#b3a9f0", label=f"n_probe = {npv}")
            for xi, v in zip(x, vals):
                ax.annotate(f"{v:+.0f}%", (xi, v), textcoords="offset points", xytext=(0, 3 if v >= 0 else -10),
                            ha="center", fontsize=7, color="#52514e")
        ax.axhline(0, color="#52514e", linewidth=0.8)
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(ds)
        ax.set_ylabel("изменение q50 от границы, %")
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle("Общая граница отсечения: q50 с границей относительно без неё (ниже нуля — ускорение)", fontsize=10)
    save(fig, out, "fig_bound_granules")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(cfg.BENCH_DIR / "report" / "figures_stage5"))
    ap.add_argument("--machine", default=None)
    a = ap.parse_args()
    m = cfg.Machine(a.machine)
    out = Path(a.out)
    abl = load(m, "stage5_ablations_s3")
    fig_bound(abl, out)
    fig_simd(abl, out)
    fig_granularity(pd.concat([abl]), out)
    fig_hnsw_k100(load(m, "stage5_hnsw_k100_s3"), load(m, "stage3_main_s3"), out)
    fig_throughput(load(m, "stage5_throughput_s3"), out)
    fig_bound_granules(abl, load(m, "stage5_bound_s3"), out)


if __name__ == "__main__":
    main()
