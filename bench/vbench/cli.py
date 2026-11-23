"""`python -m vbench <command>` entry point."""

import argparse
import json
import sys
import time

from . import config as cfg
from .client import Client
from .server import Server


def _machine(args):
    return cfg.Machine(args.machine)


def _client(machine, profile_name):
    return Client(machine, machine.profile(profile_name))


# --- server ----------------------------------------------------------------

def cmd_server(args):
    m = _machine(args)
    srv = Server(m, m.profile(args.profile))
    if args.action == "start":
        srv.start()
        cl = _client(m, args.profile)
        cl.dump_server_info(args.dump_dir or srv.dir / "dumps")
        print(f"[server] version {cl.version()}, dumps in {args.dump_dir or srv.dir / 'dumps'}")
    elif args.action == "stop":
        srv.stop()
    elif args.action == "restart":
        srv.restart()
    elif args.action == "status":
        print(json.dumps(srv.status()))
    elif args.action == "wipe":
        srv.wipe_data()
        print(f"[server] wiped {srv.data_dir}")


def cmd_check_settings(args):
    m = _machine(args)
    exp = cfg.load_yaml(args.config)
    profile = args.profile or exp["profile"]
    cl = _client(m, profile)
    names = cfg.experiment_settings(exp)
    cl.check_settings(names)
    print(f"[check] {len(names)} settings of {args.config} known to profile {profile} ({cl.version()}): OK")


# --- data ------------------------------------------------------------------

def cmd_prepare_data(args):
    from . import datasets, schema

    m = _machine(args)
    spec = cfg.dataset_spec(args.dataset)
    if not args.skip_convert:
        datasets.prepare(m, spec, rows=args.rows)
    if args.no_load:
        return
    ds = datasets.Dataset(m, spec)
    cl = _client(m, args.profile)
    exists = cl.scalar(f"SELECT count() FROM system.tables WHERE database = currentDatabase() AND name = '{ds.table}'")
    if exists and not args.reload:
        print(f"[schema] table {ds.table} exists, verifying only (use --reload to reload)")
        timings = {}
    else:
        timings = schema.load_table(cl, ds, drop_existing=True)
    check = schema.verify_table(cl, ds)
    with open(ds.dir / f"load_{args.profile}.json", "w") as f:
        json.dump({"timings": timings, "verify": check, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)


def cmd_index(args):
    from . import datasets, schema

    m = _machine(args)
    ds = datasets.Dataset(m, cfg.dataset_spec(args.dataset))
    cl = _client(m, args.profile)
    if args.action == "add":
        params = json.loads(args.params) if args.params else {}
        out = args.out or (m.runs_dir / "index" / f"{args.profile}_{args.dataset}_{args.method}_g{args.granularity}.json")
        info = schema.add_index(cl, ds, args.method, params, args.granularity, out_json=out,
                                build_via_insert=m.profile(args.profile).get("build_via_insert", False))
        print(json.dumps(info, indent=1, default=str))
    elif args.action == "drop":
        schema.drop_index(cl, ds)
    elif args.action == "info":
        print(json.dumps(schema.index_info(cl, ds), indent=1))


def cmd_gt(args):
    from . import datasets, groundtruth

    m = _machine(args)
    ds = datasets.Dataset(m, cfg.dataset_spec(args.dataset))
    cl = _client(m, args.profile)
    for flt in args.filters:
        ids, dists, info = groundtruth.compute_gt(cl, ds, flt, force=args.force)
        print(f"[gt] {args.dataset}/{flt}: {ids.shape} {'(cached)' if info['cached'] else ''} {info['path']}")
        if flt == "none" and ds.neighbors is not None:
            r, _ = groundtruth.recall_at_k(ids, ds.neighbors, 100)
            r_eps, _ = groundtruth.recall_eps(ids, ds.neighbors, ds, 100)
            print(f"[gt] V2: GT(ClickHouse) vs hdf5 neighbors: recall@100 = {r:.4f}, eps-recall = {r_eps:.4f}")
        elif flt == "none":
            print("[gt] V2 skipped: hdf5 neighbors not valid for a row subset")
        if args.v1:
            k = args.v1
            res = groundtruth.run_exact(cl, ds, flt, k=k)
            r, per = groundtruth.recall_at_k(res, ids, k)
            print(f"[gt] V1: exact search vs GT at k={k}: recall = {r:.4f} (min per query {per.min():.3f})")


# --- runs ------------------------------------------------------------------

def cmd_run(args):
    from .runner import Runner

    m = _machine(args)
    exp = cfg.load_yaml(args.config)
    if args.run_id:
        exp["run_id"] = args.run_id
    for key in ("queries", "repeats", "warmup"):
        if getattr(args, key) is not None:
            exp[key] = getattr(args, key)
    if args.dry_run:
        from . import scenarios
        scs = scenarios.expand(exp, m.profile(exp["profile"]).get("required_settings"))
        print(f"{len(scs)} scenarios:")
        for sc in scs:
            print(f"  {sc['order']:3d} {sc['scenario_id']}")
        return
    Runner(m, exp, cfg.config_path(args.config), resume=not args.no_resume, keep_server=args.keep_server,
           limit=args.limit, machine_busy=args.machine_busy).run()


def cmd_aggregate(args):
    from . import aggregate

    m = _machine(args)
    aggregate.aggregate(m.runs_dir / "results" / args.run_id)


def cmd_plot(args):
    from . import plots

    m = _machine(args)
    plots.plot_all(m.runs_dir / "results" / args.run_id, out_dir=args.out)


def cmd_tables(args):
    from . import tables

    m = _machine(args)
    paths = tables.tables_all(m.runs_dir / "results" / args.run_id, out_dir=args.out)
    if args.check:
        tables.check_latex(paths, m.runs_dir / "results" / args.run_id / "latex_check")


def cmd_diag_b8(args):
    from . import diag

    m = _machine(args)
    diag.run_all(m, args.profile, args.dataset, queries=args.queries, granularity=args.granularity,
                 skip=args.skip or (), keep_server=args.keep_server)


def cmd_validate(args):
    from . import validate

    m = _machine(args)
    ok = validate.run_all(m, args.profile, args.dataset, queries=args.queries, keep_server=args.keep_server,
                          only=args.only, machine_busy=args.machine_busy)
    sys.exit(0 if ok else 1)


def build_parser():
    p = argparse.ArgumentParser(prog="vbench", description="ClickHouse vector search benchmark stand")
    p.add_argument("--machine", default=None, help="machine YAML (default: $VBENCH_MACHINE or machine_m4)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("server", help="start/stop/status/restart/wipe a server profile")
    s.add_argument("action", choices=["start", "stop", "status", "restart", "wipe"])
    s.add_argument("--profile", required=True)
    s.add_argument("--dump-dir", default=None, help="where to dump build_options/settings (default: server dir)")
    s.set_defaults(func=cmd_server)

    s = sub.add_parser("check-settings", help="fail-close check that all settings of an experiment YAML exist")
    s.add_argument("config")
    s.add_argument("--profile", default=None)
    s.set_defaults(func=cmd_check_settings)

    s = sub.add_parser("prepare-data", help="download/convert a dataset and load it into the server")
    s.add_argument("dataset")
    s.add_argument("--profile", required=True)
    s.add_argument("--rows", type=int, default=None, help="use only the first N train rows")
    s.add_argument("--skip-convert", action="store_true", help="reuse existing train.npy")
    s.add_argument("--no-load", action="store_true", help="only download/convert")
    s.add_argument("--reload", action="store_true", help="drop and reload the table if it exists")
    s.set_defaults(func=cmd_prepare_data)

    s = sub.add_parser("index", help="add/drop/info of the vector index on a dataset table")
    s.add_argument("action", choices=["add", "drop", "info"])
    s.add_argument("dataset")
    s.add_argument("--profile", required=True)
    s.add_argument("--method", default="hnsw", help="hnsw | pdx_s2 | pdx | pdx_bond")
    s.add_argument("--granularity", type=int, default=64)
    s.add_argument("--params", default=None, help='JSON, e.g. {"m": 32, "ef_construction": 128}')
    s.add_argument("--out", default=None, help="index.json path")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("gt", help="compute/cache ground truth and check V1/V2")
    s.add_argument("dataset")
    s.add_argument("--profile", required=True)
    s.add_argument("--filters", nargs="+", default=["none"])
    s.add_argument("--force", action="store_true")
    s.add_argument("--v1", type=int, default=None, metavar="K", help="also run exact search at k and compare with GT")
    s.set_defaults(func=cmd_gt)

    s = sub.add_parser("run", help="run an experiment YAML (resumable), results in <runs>/results/<run_id>/")
    s.add_argument("config")
    s.add_argument("--run-id", default=None, help="override run_id of the YAML")
    s.add_argument("--queries", type=int, default=None, help="override Q")
    s.add_argument("--repeats", type=int, default=None, help="override R")
    s.add_argument("--warmup", type=int, default=None)
    s.add_argument("--limit", type=int, default=None, help="only the first N scenarios (smoke test)")
    s.add_argument("--no-resume", action="store_true", help="ignore rows already in runs.jsonl")
    s.add_argument("--keep-server", action="store_true", help="do not stop the server at the end")
    s.add_argument("--dry-run", action="store_true", help="only print the expanded scenario list")
    s.add_argument("--machine-busy", action="store_true",
                   help="mark the run: other heavy load on the machine, timings not representative")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("aggregate", help="runs.jsonl -> scenarios.csv (median over reps), recall.csv")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_aggregate)

    s = sub.add_parser("plot", help="figures (PDF + PNG) from an aggregated run")
    s.add_argument("run_id")
    s.add_argument("--out", default=None, help="output dir (default: bench/report/figures)")
    s.set_defaults(func=cmd_plot)

    s = sub.add_parser("tables", help="LaTeX tables from an aggregated run")
    s.add_argument("run_id")
    s.add_argument("--out", default=None, help="output dir (default: bench/report/tables)")
    s.add_argument("--check", action="store_true", help="compile the tables with xelatex (if available)")
    s.set_defaults(func=cmd_tables)

    s = sub.add_parser("diag-b8", help="B8 diagnostics: rescoring 0/1, condition cache, hnsw bf16 vs f32 on one binary")
    s.add_argument("--profile", required=True)
    s.add_argument("--dataset", default="sift1m")
    s.add_argument("--queries", type=int, default=200)
    s.add_argument("--granularity", type=int, default=64)
    s.add_argument("--skip", nargs="*", default=None, help="subset to skip: hnsw_f32 hnsw_bf16 pdx")
    s.add_argument("--keep-server", action="store_true")
    s.set_defaults(func=cmd_diag_b8)

    s = sub.add_parser("validate", help="stand validation V1-V10 (PASS/FAIL/SKIPPED, exit 1 on FAIL)")
    s.add_argument("--profile", required=True)
    s.add_argument("--dataset", default="sift1m")
    s.add_argument("--queries", type=int, default=100, help="queries per check")
    s.add_argument("--only", nargs="*", default=None, help="subset of checks, e.g. V1 V7")
    s.add_argument("--keep-server", action="store_true")
    s.add_argument("--machine-busy", action="store_true", help="mark the report: timing checks run under load")
    s.set_defaults(func=cmd_validate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except cfg.ConfigError as e:
        sys.exit(f"error: {e}")
