#!/bin/bash
# Correctness checks of the PDX index: unit tests, stateless tests, memory limit and cancellation of a build.
set -uo pipefail
cd "$(dirname "$0")"
CH=${CH:-/usr/bin/clickhouse}
UNIT=${UNIT:-/usr/bin/unit_tests_dbms}
TESTS=${TESTS:-/ch-tests}
OUT=${OUT:-/out}
WORK=${WORK:-/tmp/ci_check}
JOBS=${JOBS:-8}
export CLICKHOUSE_HOST=127.0.0.1 CLICKHOUSE_PORT_TCP=${PORT_TCP:-9000} CLICKHOUSE_PORT_HTTP=${PORT_HTTP:-8123}
export CLICKHOUSE_CONFIG=$WORK/etc/config.xml
export UBSAN_OPTIONS=print_stacktrace=1
# These need the full CI environment of ClickHouse.
SKIP=(04661_vector_search_quantize_pq_codebook_mark_range 04040_vector_search_cache_eviction_on_mutation
      02354_vector_search_distributed_index_analysis)

mkdir -p "$OUT" "$WORK"/etc/{config.d,users.d} "$WORK"/test_tmp
failed=0
result() { # name, exit code
    local status=PASS
    [ "$2" = 0 ] || { status=FAIL; failed=1; }
    echo "$status  $1" | tee -a "$OUT/summary.txt"
}
client() { "$CH" client --host 127.0.0.1 --port "$CLICKHOUSE_PORT_TCP" "$@"; }

"$CH" local --path "$WORK/local" -q "SELECT version(), (SELECT value FROM system.build_options WHERE name = 'GIT_HASH')" | tee "$OUT/version.txt"

"$UNIT" --gtest_filter='Pdx*' > "$OUT/unit_tests.log" 2>&1
result "unit tests" $?

cp "$TESTS"/server/{config,users}.xml "$WORK/etc/"
cp "$TESTS"/config/config.d/{clusters,small_caches}.xml "$WORK/etc/config.d/"
cp "$TESTS"/config/users.d/{log_queries,access_management,database_atomic_drop_detach_sync,timeouts,no_fsync_metadata}.xml "$WORK/etc/users.d/"
[ -n "${EXTRA_CONFIG:-}" ] && cp "$EXTRA_CONFIG" "$WORK/etc/config.d/zz_extra.xml"
cat > "$WORK/etc/config.d/z_paths.xml" <<XML
<clickhouse>
    <tcp_port>$CLICKHOUSE_PORT_TCP</tcp_port>
    <http_port>$CLICKHOUSE_PORT_HTTP</http_port>
    <listen_host replace="replace">0.0.0.0</listen_host>
    <mysql_port remove="1"/>
    <postgresql_port remove="1"/>
    <path>$WORK/data/</path>
    <tmp_path>$WORK/data/tmp/</tmp_path>
    <user_files_path>$WORK/data/user_files/</user_files_path>
    <format_schema_path>$WORK/data/format_schemas/</format_schema_path>
    <user_directories replace="replace">
        <users_xml><path>users.xml</path></users_xml>
        <local_directory><path>$WORK/data/access/</path></local_directory>
    </user_directories>
    <logger><level>debug</level><log>$OUT/server.log</log><errorlog>$OUT/server.err.log</errorlog></logger>
</clickhouse>
XML

(cd "$WORK" && exec "$CH" server --config-file "$WORK/etc/config.xml") > "$OUT/server.stdout.log" 2>&1 &
server=$!
# Jenkins archives the logs as another user
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null; chmod -R a+rX "$OUT"' EXIT
for _ in $(seq 1 120); do client -q "SELECT 1" > /dev/null 2>&1 && break; sleep 1; done
client -q "SELECT 1" > /dev/null
result "server start" $?

run_tests() { # name, arguments of clickhouse-test
    local name=$1 log=$OUT/$1.log ok bad
    shift
    (cd "$TESTS" && ./clickhouse-test -b "$CH" --tmp "$WORK/test_tmp" --jobs "$JOBS" --no-left-queries-check "$@" --skip "${SKIP[@]}") > "$log" 2>&1
    ok=$(grep -c '\[ OK ' "$log")
    bad=$(grep -c '\[ FAIL ' "$log")
    # the reason of every failure, without the stack traces
    grep -A 40 '\[ FAIL ' "$log" | grep -vE '^[0-9]+\. |^ *$|\[ OK ' | cut -c1-400 | head -150
    [ "$ok" -gt 0 ] && [ "$bad" = 0 ]
    result "$name: $ok passed, $bad failed" $?
}
run_tests stateless --no-random-settings --no-random-merge-tree-settings vector_search vector_similarity
run_tests stateless_random --test-runs 3 vector_search_pdx vector_search_hnsw_format

kill -0 "$server" 2> /dev/null && ! grep -q '<Fatal>' "$OUT/server.log"
result "server did not crash" $?

pdx_table() { # name, dimensions
    client -q "DROP TABLE IF EXISTS $1"
    client --allow_experimental_pdx_vector_similarity_index 1 -q "CREATE TABLE $1 (id UInt32, v Array(Float32), INDEX i v TYPE vector_similarity('pdx', 'L2Distance', $2) GRANULARITY 100) ENGINE = MergeTree ORDER BY id"
}

pdx_table matrix 4096
# not a pipe: with pipefail the expected error of the client would be the status
error=$(client --max_memory_usage 100000000 -q "INSERT INTO matrix SELECT 1, arrayWithConstant(4096, 1.)" 2>&1)
[[ $error == *MEMORY_LIMIT_EXCEEDED* ]]
result "memory limit of the rotation matrix" $?

# A long build in one thread must stop soon after max_execution_time.
if [ -z "${SANITIZE:-}" ]; then
    echo "<clickhouse><max_build_vector_similarity_index_thread_pool_size>1</max_build_vector_similarity_index_thread_pool_size></clickhouse>" > "$WORK/one_thread.xml"
    local_ch() { "$CH" local --config-file "$WORK/one_thread.xml" --path "$WORK/cancel" --time -q "$1" 2>&1; }
    local_ch "CREATE TABLE source (id UInt32, v Array(Float32) CODEC(NONE)) ENGINE = MergeTree ORDER BY id;
              INSERT INTO source SELECT number, arrayMap(i -> toFloat32(sipHash64(number, i) % 1000), range(512)) FROM numbers(200000);
              SET allow_experimental_pdx_vector_similarity_index = 1;
              CREATE TABLE t (id UInt32, v Array(Float32) CODEC(NONE), INDEX i v TYPE vector_similarity('pdx', 'L2Distance', 512) GRANULARITY 100) ENGINE = MergeTree ORDER BY id"
    insert="INSERT INTO t SELECT * FROM source SETTINGS max_threads = 1, max_insert_threads = 1, max_block_size = 1000000, preferred_block_size_bytes = 0, min_insert_block_size_rows = 200000, min_insert_block_size_bytes = 0"
    full=$(local_ch "$insert" | grep -E '^[0-9.]+$' | tail -1)
    limited=$(local_ch "$insert, max_execution_time = 2" | grep -E '^[0-9.]+$' | tail -1)
    echo "build of the index: $full s, with max_execution_time = 2: $limited s"
    awk -v full="$full" -v limited="$limited" 'BEGIN { exit !(limited > 0 && limited < full / 2) }'
    result "cancellation of a build" $?
fi

exit $failed
