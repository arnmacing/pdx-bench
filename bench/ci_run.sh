#!/bin/bash
# CI entry point: bash ci_run.sh <experiment config name>
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
cfg=$1
out=${OUT:-/out}

read -r profile run_id runs_dir datasets_dir datasets < <($PY - "$cfg" <<'PYEOF'
import sys
from vbench import config as c
exp = c.load_yaml(c.config_path(sys.argv[1]))
m = c.Machine()
print(exp["profile"], exp["run_id"], m.runs_dir, m.datasets_dir, " ".join(exp["datasets"]))
PYEOF
)

$PY -m vbench server start --profile "$profile"
for ds in $datasets; do
    skip=()
    [ -f "$datasets_dir/$ds/meta.json" ] && skip=(--skip-convert)
    $PY -m vbench prepare-data "$ds" --profile "$profile" ${skip[@]+"${skip[@]}"}
done
$PY -m vbench server stop --profile "$profile"

rc=0
$PY -m vbench run "$cfg" || rc=$?

res="$runs_dir/results/$run_id"
if [ -f "$res/runs.jsonl" ]; then
    # the measurements are archived even when a report step fails
    $PY -m vbench aggregate "$run_id" || rc=$?
    $PY -m vbench plot "$run_id" --out "$res/figures" || rc=$?
    $PY -m vbench tables "$run_id" --out "$res/tables" || rc=$?
    mkdir -p "$out"
    tar -C "$runs_dir/results" --exclude="$run_id/query_log" -cf - "$run_id" | tar -C "$out" -xf -
    tar -C "$runs_dir" --exclude="*-server*" -cf - logs | tar -C "$out" -xf -
fi
exit $rc
