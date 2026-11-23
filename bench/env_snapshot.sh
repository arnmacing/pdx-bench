#!/usr/bin/env bash
# env_snapshot.sh — снимок окружения стенда в виде JSON (одна строка на stdout).
# Использование: env_snapshot.sh [CLICKHOUSE_BINARY] [CLICKHOUSE_REPO] [BUILD_DIR ...]
#   CLICKHOUSE_BINARY — бинарь, чьи build_options/версия попадают в снимок
#                       (по умолчанию $CLICKHOUSE_BINARY или `clickhouse` из PATH);
#   CLICKHOUSE_REPO   — git-репозиторий ClickHouse для ревизии (по умолчанию $CLICKHOUSE_REPO);
#   BUILD_DIR ...     — каталоги сборки, из CMakeCache.txt которых читаются флаги.
# Вывод копируется в run_meta.json каждого прогона стенда. Только bash + python3.
set -u
BIN="${1:-${CLICKHOUSE_BINARY:-$(command -v clickhouse 2>/dev/null || true)}}"
REPO="${2:-${CLICKHOUSE_REPO:-}}"
shift 2 2>/dev/null || shift $# 2>/dev/null
BUILD_DIRS=("$@")

v() { "$@" 2>/dev/null | head -1 || true; }   # первая строка вывода или пусто
OS=$(uname -s)
if [ "$OS" = "Darwin" ]; then
  CPU=$(v sysctl -n machdep.cpu.brand_string); NCPU=$(v sysctl -n hw.ncpu); MEM=$(v sysctl -n hw.memsize)
  PCPU=$(v sysctl -n hw.perflevel0.physicalcpu); ECPU=$(v sysctl -n hw.perflevel1.physicalcpu)
  OSVER="$(v sw_vers -productName) $(v sw_vers -productVersion) ($(v sw_vers -buildVersion))"
  FLAGS=$(v sysctl -n machdep.cpu.features)
else
  CPU=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //'); NCPU=$(nproc 2>/dev/null)
  MEM=$(( $(grep -m1 MemTotal /proc/meminfo 2>/dev/null | awk '{print $2}') * 1024 ))
  PCPU=""; ECPU=""; OSVER=$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")
  FLAGS=$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | tr ' ' '\n' | grep -E '^(avx2|avx512f|avx512vnni|avx512bw|fma|sse4_2)$' | tr '\n' ' ')
fi
UNAME=$(v uname -a)
CXX=""; CXX_VER=""
for d in "${BUILD_DIRS[@]}"; do
  c=$(grep -m1 '^CMAKE_CXX_COMPILER:' "$d/CMakeCache.txt" 2>/dev/null | cut -d= -f2-)
  [ -n "$c" ] && CXX="$c" && break
done
[ -z "$CXX" ] && CXX=$(command -v clang++ 2>/dev/null || true)
[ -n "$CXX" ] && CXX_VER=$(v "$CXX" --version)
CMAKE_VER=$(v cmake --version); NINJA_VER=$(v ninja --version); CCACHE_VER=$(v ccache --version)
PY_VER=$(v python3 --version); RUST=$(rustup toolchain list 2>/dev/null | tr '\n' ';')
GIT_HEAD=""; GIT_DATE=""; GIT_BRANCH=""; GIT_DESCRIBE=""
if [ -n "$REPO" ] && git -C "$REPO" rev-parse HEAD >/dev/null 2>&1; then
  GIT_HEAD=$(git -C "$REPO" rev-parse HEAD); GIT_DATE=$(git -C "$REPO" log -1 --format=%cd --date=iso)
  GIT_BRANCH=$(git -C "$REPO" rev-parse --abbrev-ref HEAD); GIT_DESCRIBE=$(git -C "$REPO" describe --tags --always 2>/dev/null)
fi
BIN_SIZE=""; BIN_SHA=""; BIN_VER=""; BIN_OPTS=""
if [ -n "$BIN" ] && [ -x "$BIN" ]; then
  BIN_SIZE=$(stat -f %z "$BIN" 2>/dev/null || stat -c %s "$BIN" 2>/dev/null)
  BIN_SHA=$(shasum -a 256 "$BIN" 2>/dev/null | cut -d' ' -f1 || sha256sum "$BIN" | cut -d' ' -f1)
  BIN_VER=$(v "$BIN" --version)
  BIN_OPTS=$("$BIN" local -q "select name, value from system.build_options where name in ('USE_PDX','USE_USEARCH','CXX_COMPILER','BUILD_TYPE','CMAKE_BUILD_TYPE','GIT_HASH','GIT_BRANCH','SYSTEM_PROCESSOR','VERSION_DESCRIBE') format TSV" 2>/dev/null)
fi
CMAKE_FLAGS=""
for d in "${BUILD_DIRS[@]}"; do
  f=$(grep -E '^(CMAKE_BUILD_TYPE|ENABLE_PDX|ENABLE_USEARCH|SANITIZE|ENABLE_THINLTO|ENABLE_TESTS|X86_ARCH_LEVEL|ARCH_NATIVE|CMAKE_CXX_COMPILER|ENABLE_RUST):' "$d/CMakeCache.txt" 2>/dev/null | tr '\n' ';')
  CMAKE_FLAGS="$CMAKE_FLAGS$d|$f"$'\n'
done

python3 - "$CPU" "$NCPU" "$PCPU" "$ECPU" "$MEM" "$OSVER" "$UNAME" "$FLAGS" "$CXX" "$CXX_VER" "$CMAKE_VER" "$NINJA_VER" "$CCACHE_VER" "$PY_VER" "$RUST" "$GIT_HEAD" "$GIT_DATE" "$GIT_BRANCH" "$GIT_DESCRIBE" "$BIN" "$BIN_SIZE" "$BIN_SHA" "$BIN_VER" "$BIN_OPTS" "$CMAKE_FLAGS" <<'PY'
import sys, json, datetime, socket
a = sys.argv[1:]
def kv(tsv):
    return {l.split('\t')[0]: l.split('\t', 1)[1] for l in tsv.splitlines() if '\t' in l}
flags = {}
for line in a[24].splitlines():
    if '|' in line:
        d, f = line.split('|', 1)
        flags[d] = {p.split(':')[0]: p.split('=', 1)[1] for p in f.split(';') if '=' in p}
snap = {
  "snapshot_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
  "hostname": socket.gethostname(),
  "machine": {"cpu": a[0], "logical_cpus": a[1], "perf_cores": a[2], "eff_cores": a[3], "mem_bytes": a[4], "os": a[5], "uname": a[6], "cpu_flags": a[7]},
  "toolchain": {"cxx": a[8], "cxx_version": a[9], "cmake": a[10], "ninja": a[11], "ccache": a[12], "python": a[13], "rustup_toolchains": [t for t in a[14].split(';') if t]},
  "clickhouse_git": {"head": a[15], "commit_date": a[16], "branch": a[17], "describe": a[18]},
  "clickhouse_binary": {"path": a[19], "size_bytes": a[20], "sha256": a[21], "version": a[22], "build_options": kv(a[23])},
  "build_dirs": flags,
}
print(json.dumps(snap, ensure_ascii=False))
PY
