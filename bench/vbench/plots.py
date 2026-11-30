"""Figures from an aggregated run (scenarios.csv + canary.csv) -> report/figures/*.{pdf,png}.

Style follows the dataviz skill: one fixed categorical colour per method in every figure
(validated palette, light surface), thin marks, recessive grid, log-Y for latency, a legend
whenever there are >= 2 series, no dual axes (small multiples instead)."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import aggregate  # noqa: E402
from .config import BENCH_DIR  # noqa: E402

# Fixed order of categorical hues (dataviz reference palette, light mode). A method keeps
# its colour in every figure; unknown methods get gray.
METHOD_COLORS = {
    "exact": "#2a78d6", "exact_plain": "#008300",
    "hnsw": "#eb6834", "hnsw_bf16": "#eda100",
    "pdx_s2": "#1baf7a", "pdx_bond": "#e87ba4", "pdx_core": "#e87ba4", "pdx": "#6250d6", "pdx_scalar": "#9c8fe8",
}
METHOD_LABELS = {"exact": "exact (brute force)", "pdx_s2": "pdx_s2 (S2, brute force)", "hnsw": "hnsw f32",
                 "hnsw_bf16": "hnsw bf16", "pdx": "pdx (cwida IVF)", "pdx_scalar": "pdx, scalar kernels",
                 "pdx_bond": "pdx_bond"}
GRAY = "#8a8985"
SWEEP_LABEL = {"hnsw_candidate_list_size_for_search": "ef", "vector_search_pdx_n_probe": "n_probe"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7, "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfb",
})


def fmt(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


def color(method):
    return METHOD_COLORS.get(method, GRAY)


def label(method):
    return METHOD_LABELS.get(method, method)


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"[plot] {out_dir / name}.pdf/.png")


def operating_points(df, target=0.95):
    """One row per method: for a sweep the cheapest point with recall >= target (else the best
    recall); single-point methods as they are."""
    rows = []
    for method, g in df.groupby("method", sort=False):
        ok = g[g["recall_mean"] >= target]
        pick = ok.sort_values("lat_p50_us").iloc[0] if len(ok) else g.sort_values("recall_mean").iloc[-1]
        rows.append(pick)
    return pd.DataFrame(rows)


def base_scenarios(scen):
    """The main-matrix scenarios: latency mode, no filter, no ablation flags."""
    return scen[(scen["mode"] == "latency") & (scen["filter"] == "none") & (scen["ablation"].fillna("{}") == "{}")]


# --- figures -----------------------------------------------------------------------

def fig_recall_latency(scen, ds, k, out_dir):
    df = base_scenarios(scen)
    df = df[(df["dataset"] == ds) & (df["k"] == k)]
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("sweep_value")
        y = g["lat_p50_us"] / 1000
        if g["sweep_name"].notna().any():
            ax.plot(g["recall_mean"], y, "-o", color=color(method), label=label(method), markeredgecolor="white")
            name = SWEEP_LABEL.get(g["sweep_name"].iloc[0], g["sweep_name"].iloc[0])
            _, labels = sweep_positions(g)
            for (_, r), lab in zip(g.iterrows(), labels):
                ax.annotate(f"{name}={lab}", (r["recall_mean"], r["lat_p50_us"] / 1000),
                            textcoords="offset points", xytext=(5, 4), fontsize=7, color="#52514e")
        else:
            ax.plot(g["recall_mean"], y, "D", color=color(method), label=label(method), markersize=9, markeredgecolor="white")
            if method.startswith("exact"):
                ax.axhline(y.iloc[0], color=color(method), linewidth=1, linestyle="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(f"Recall@{k}")
    ax.set_ylabel("p50 latency, ms (log)")
    ax.set_title(f"{ds}: Recall@{k} vs p50 latency (median of repetitions)")
    ax.legend(loc="best")
    save(fig, out_dir, f"fig_recall_latency_{ds}_k{k}")


def fig_tail(scen, ds, out_dir):
    df = base_scenarios(scen)
    df = df[df["dataset"] == ds]
    if df.empty:
        return
    k = int(df["k"].min())
    ops = operating_points(df[df["k"] == k])
    fig, ax = plt.subplots(figsize=(max(6.2, 1.25 * len(ops)), 3.8))
    quantiles = ["lat_p50_us", "lat_p95_us", "lat_p99_us"]
    width = 0.8 / len(quantiles)
    x = np.arange(len(ops))
    alphas = [1.0, 0.7, 0.45]
    for j, (q, a) in enumerate(zip(quantiles, alphas)):
        vals = ops[q].values / 1000
        bars = ax.bar(x + (j - 1) * width, vals, width * 0.92, color=[color(m) for m in ops["method"]], alpha=a,
                      label=q.replace("lat_", "").replace("_us", ""), edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=6.5, color="#52514e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label(r['method'])}\n" + (f"{SWEEP_LABEL.get(r['sweep_name'], r['sweep_name'])}={sweep_positions(r.to_frame().T)[1][0]}\n" if pd.notna(r["sweep_name"]) else "")
                        + f"R@{k}={r['recall_mean']:.3f}" for _, r in ops.iterrows()], fontsize=7)
    ax.set_ylabel("latency, ms (log)")
    ax.set_title(f"{ds}: p50 / p95 / p99 at the operating point (recall >= 0.95 or best)")
    ax.legend(title="quantile (shade)", loc="upper left")
    save(fig, out_dir, f"fig_tail_{ds}")


EXPLAIN_COLS = [("clusters_probed_per_query", "clusters probed / granule"), ("vectors_in_probed_fraction", "vectors in probed clusters, fraction"),
                ("candidates_per_query", "candidate rows returned / query"), ("coords_fraction", "coordinates scanned, fraction"),
                ("pruned_fraction", "vectors pruned, fraction")]


def sweep_positions(g):
    """x positions of a sweep: for n_probe the value at which every cluster is probed is shown at the
    real number of clusters per granule (the YAML uses a large sentinel for `all`)."""
    x = g["sweep_value"].astype(float).values.copy()
    labels = [str(int(v)) for v in x]
    if "probed_fraction" in g and g["probed_fraction"].notna().any():
        full = g["probed_fraction"].fillna(0).values >= 0.999
        if full.any() and g["clusters_probed_per_query"].notna().any():
            x[full] = g["clusters_probed_per_query"].values[full]
            labels = [("all" if f else l) for f, l in zip(full, labels)]
    return x, labels


def fig_explain(scen, ds, out_dir):
    """What the PDX index does per query vs n_probe (small multiples, one metric per axis, recall last).
    Only drawn when the PDX ProfileEvents exist in the run (s3)."""
    df = base_scenarios(scen)
    df = df[(df["dataset"] == ds) & df["sweep_name"].notna() & df["kind"].isin(["pdx", "pdx_scalar", "pdx_bond"])]
    if not df.empty:
        df = df[df["k"] == df["k"].min()]   # one k per figure (candidates / query scale with k)
    cols = [(c, t) for c, t in EXPLAIN_COLS if c in df.columns and df[c].notna().any()]
    if df.empty or not cols:
        print(f"[plot] fig_explain_{ds}: no PDX events in the run, skipped")
        return
    fig, axes = plt.subplots(1, len(cols) + 1, figsize=(3.1 * (len(cols) + 1), 3.4))
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("sweep_value")
        x, labels = sweep_positions(g)
        for ax, (c, title) in zip(axes, cols + [("recall_mean", f"Recall@{int(g['k'].iloc[0])}")]):
            ax.plot(x, g[c], "-o", color=color(method), label=label(method), markeredgecolor="white")
            ax.set_title(title, fontsize=8.5)
            ax.set_xscale("log", base=2)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7)
            ax.set_xlabel(SWEEP_LABEL.get(g["sweep_name"].iloc[0], g["sweep_name"].iloc[0]))
            if c.endswith("fraction"):
                ax.set_ylim(0, 1.05)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{ds}: what the PDX index does per query, k = {int(df['k'].iloc[0])} (x = clusters probed per granule)")
    save(fig, out_dir, f"fig_explain_{ds}")


def fig_cold_warm(scen, out_dir):
    df = base_scenarios(scen)
    df = df[df["cold_p50_us"].notna()]
    if df.empty:
        return
    rows = []
    for ds, g in df.groupby("dataset", sort=False):
        rows.append(operating_points(g[g["k"] == g["k"].min()]).assign(dataset=ds))
    ops = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(max(6.2, 1.0 * len(ops)), 3.8))
    x = np.arange(len(ops))
    w = 0.38
    ax.bar(x - w / 2, ops["cold_p50_us"] / 1000, w, color=[color(m) for m in ops["method"]], alpha=0.45,
           edgecolor="white", label="cold (restart + DROP caches, first queries)")
    ax.bar(x + w / 2, ops["lat_p50_us"] / 1000, w, color=[color(m) for m in ops["method"]], alpha=1.0,
           edgecolor="white", label="warm (after warmup)")
    for xi, (_, r) in zip(x, ops.iterrows()):
        ax.annotate(fmt(r["cold_p50_us"] / 1000), (xi - w / 2, r["cold_p50_us"] / 1000), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=6.5, color="#52514e")
        ax.annotate(fmt(r["lat_p50_us"] / 1000), (xi + w / 2, r["lat_p50_us"] / 1000), textcoords="offset points",
                    xytext=(0, 2), ha="center", fontsize=6.5, color="#52514e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['dataset']}\n{label(r['method'])}" for _, r in ops.iterrows()], fontsize=6.5)
    ax.set_ylabel("p50 latency, ms (log)")
    ax.set_title("Cold vs warm p50 (shade = state, colour = method)")
    ax.legend(loc="upper left")
    save(fig, out_dir, "fig_cold_warm")


def fig_canary(run_dir, out_dir, limit=0.15):
    path = Path(run_dir) / "canary.csv"
    if not path.exists():
        return
    can = pd.read_csv(path)
    if can.empty:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for ds, g in can.groupby("dataset", sort=False):
        base = g["p50_us"].iloc[0] / 1000
        ax.axhspan(base * (1 - limit), base * (1 + limit), color="#e4e3df", alpha=0.5, lw=0)
        ax.plot(g["scenarios_done"], g["p50_us"] / 1000, "-o", color=color("exact"), markeredgecolor="white", label=f"{ds}: exact canary p50")
        hot = g[g["thermal_suspect"] == 1]
        if len(hot):
            ax.plot(hot["scenarios_done"], hot["p50_us"] / 1000, "o", color="#e34948", markersize=9, label="thermal suspect (> 15 %)")
    ax.set_xlabel("scenarios completed")
    ax.set_ylabel("canary p50, ms")
    ax.set_title("Thermal canary: fixed exact query every 10 scenarios (band = ±15 % of first)")
    ax.legend(loc="best")
    save(fig, out_dir, "fig_canary")


def plot_all(run_dir, out_dir=None):
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else BENCH_DIR / "report" / "figures"
    scen = aggregate.load_scenarios(run_dir)
    for ds in scen["dataset"].unique():
        for k in sorted(scen["k"].unique()):
            fig_recall_latency(scen, ds, int(k), out_dir)
        fig_tail(scen, ds, out_dir)
        fig_explain(scen, ds, out_dir)
    fig_cold_warm(scen, out_dir)
    fig_canary(run_dir, out_dir)
