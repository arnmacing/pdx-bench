# vbench — стенд для оценки векторного поиска в ClickHouse

Python-пакет `vbench` (этап 3 НИР): запуск серверов ClickHouse с разными бинарями,
подготовка датасетов, ground truth и Recall@k, прогон матрицы сценариев
(exact / HNSW / PDX), сбор латентности, пропускной способности, памяти,
времени построения и размера индекса.

## Установка

```
python3 -m venv .venv && .venv/bin/pip install -r bench/requirements.txt
cd bench && ../.venv/bin/python -m vbench --help
```

В Docker-образе (`Dockerfile`) пакет лежит в `/bench`, датасеты в `/data`,
результаты в `/results`; переменная `VBENCH_MACHINE=machine_docker` выбирает конфиг.

## Конфиги (`bench/configs/`)

| Файл | Что описывает |
|---|---|
| `machine_m4.yaml`, `machine_docker.yaml` | пути (датасеты, результаты, логи), параметры сервера (порты, кэши, лимит памяти), профили бинарей (`binary`, `sha256`, методы) |
| `datasets.yaml` | источники датасетов, метрика, размерность, число запросов |
| `stage3_pilot.yaml` и др. | эксперименты: профиль, датасеты, k, методы и их параметры, фильтры, настройки ClickHouse |

Машинный конфиг выбирается через `--machine` или `$VBENCH_MACHINE` (по умолчанию `machine_m4`).
Все данные вне репозитория: датасеты в `paths.datasets`, данные серверов и результаты в `paths.runs`.

## Команды

```
python -m vbench server start|stop|status|restart --profile s2
python -m vbench check-settings stage3_pilot            # настройки YAML должны существовать в system.settings (fail-close)
python -m vbench prepare-data sift1m --profile s2 [--rows 200000] [--no-load] [--reload]
python -m vbench index add sift1m --profile s2 --method hnsw --granularity 64 --params '{"m":32,"ef_construction":128}'
python -m vbench index drop sift1m --profile s2
python -m vbench gt sift1m --profile s2 --filters none sel10 --v1 10
python -m vbench run stage3_pilot [--queries Q] [--repeats R] [--limit N] [--dry-run] [--keep-server]
python -m vbench aggregate stage3_pilot                  # runs.jsonl -> scenarios.csv, recall.csv
python -m vbench plot stage3_pilot [--out DIR]           # report/figures/*.pdf,png
python -m vbench tables stage3_pilot [--check]           # report/tables/*.tex (--check: компиляция xelatex)
python -m vbench validate --profile s3 --dataset sift1m  # V1-V10, код выхода 1 при FAIL (V3/V4/V5 по pdx и pdx_bond на s3)
python -m vbench run stage3_main_s3                     # отчётный прогон этапа 3 (B9): SIFT-1M + GloVe-100, k 10/100, Q 1000, R 3
python -m vbench diag-b8 --profile s3 --dataset sift1m --queries 200   # диагностика B8: rescoring 0/1, условный кэш, hnsw bf16 vs f32
```

### Методы (`kind` в YAML)

`exact` (без индекса, `use_skip_indexes = 0`), `hnsw` (usearch; `quantization`, `m`, `ef_construction`; свип
`hnsw_candidate_list_size_for_search`), `pdx_s2` (прототип S2, brute-force), `pdx` (cwida IVF; свип
`vector_search_pdx_n_probe`, сентинел `1000000` = все кластеры; абляция `vector_search_pdx_shared_pruning_bound`),
`pdx_scalar` (тот же индекс, что `pdx`, — DDL совпадает и индекс переиспользуется, — но запросы идут с
`vector_search_pdx_kernels = 'scalar'`: скалярные ядра дистанций, C9), `pdx_bond` (своё ядро, точное отсечение).
Протокол C9 для вариантов ядер: вариант привязан к грануле в кэше индекса, поэтому драйвер перед первым запросом
сценария `pdx`/`pdx_scalar`, чей вариант отличается от загруженного в кэш, выполняет `SYSTEM DROP VECTOR SIMILARITY
INDEX CACHE` (после рестарта сервера кэш пуст); в строке результата есть `pdx_kernels` и
`pe_PDXSearchKernelVariantMismatch` (должно быть 0), в `run.log` — предупреждение при ненулевом значении.

### Протокол `run`

`run` читает экспериментальный YAML (`run_id`, `profile`, `datasets`, `k`, `methods`, `filters`,
`settings`, Q/R/warmup и т.д.), раскрывает матрицу в `scenarios.tsv` (детерминированные id,
свипы внутри блока индекса перемешаны seed-ом) и для каждого блока индекса: строит индекс
(время, `part_log`) -> холодный проход (рестарт сервера + `SYSTEM DROP VECTOR SIMILARITY INDEX /
MARK / UNCOMPRESSED CACHE`, первые 20 запросов) -> по сценариям: warmup (100 запросов,
`log_queries = 0`) -> recall-проход (clickhouse-connect, recall@k и ε-recall против GT) ->
`EXPLAIN indexes = 1` -> измерение ×R через `clickhouse-benchmark --precise --query_id_prefix`
(квантили в мкс из `system.query_log`, память, `sumMap(ProfileEvents)`) -> cooldown; канарейка
(фиксированный exact-запрос) каждые 10 сценариев -> `canary.csv`, дрейф > 15 % помечает строки
`thermal_suspect`. `required_settings` профиля применяются к каждому запросу; все имена настроек
проверяются по `system.settings` до старта (fail-close). Повторный запуск пропускает сценарии,
уже присутствующие в `runs.jsonl`. Режим пропускной способности: ключ `throughput:
{concurrency: [1, 4, 8], timelimit_s: 30}` (`--randomize`, QPS из `query_log`).

Результаты: `<runs>/results/<run_id>/{runs.jsonl, scenarios.tsv, run_meta.json (включая вывод
env_snapshot.sh), canary.csv, sql/, query_log/, explain/, index/, dumps/}`. Строка `runs.jsonl`
проверяется схемой `vbench/schema_runs.json`.

### Что делает `prepare-data`

1. Скачивает источник (hdf5 с ann-benchmarks.com или parquet с HF), проверяет/записывает sha256.
2. Конвертирует в `train.npy` (float32) и `queries.npy`; для hdf5 сохраняет `neighbors.npy`.
   Для OpenAI-1536 последние 1000 строк не вставляются и служат запросами (hold-out).
3. Загружает `train.npy` через `INSERT ... FORMAT Npy` в `<table>_raw` (движок `Log`),
   затем `INSERT INTO <table> SELECT toUInt32(rowNumberInAllBlocks()) AS id,
   toUInt8(cityHash64(id) % 100) AS category, vec FROM <table>_raw SETTINGS max_threads = 1,
   max_insert_threads = 1` (однопоточно, чтобы `id` совпадал с номером строки `.npy`),
   `OPTIMIZE TABLE ... FINAL`, `DROP` raw-таблицы.
4. Проверяет: `count() = N`, вектор по `id` побитово равен `train[id]`, `category` равномерна.

### Ground truth

`SELECT id, <metric>(vec, q) AS d FROM t [WHERE f] ORDER BY d, id LIMIT 100 SETTINGS use_skip_indexes = 0`;
кэш `<datasets>/<id>/gt/<filter>_<rows>_<key>.npz`, ключ = sha256(train.npy) + предикат + N.
`recall_at_k` — среднее по запросам |A_k ∩ G_k| / k; `recall_eps` — доля результатов,
чья дистанция (float64, numpy) не хуже k-й дистанции GT · (1 + 1e-3).

## Замечания по датасетам

- OpenAI-1536 (`openai500k`): строки по 6 КиБ, при `index_granularity_bytes` по умолчанию (10 МиБ) марки
  адаптивно режутся по ~2048 строк и гранула индекса `GRANULARITY 16` содержит 32k вместо 131k векторов (C10).
  В `datasets.yaml` для этого датасета задано `table_settings: {index_granularity_bytes: 1073741824}`
  (`load_table` добавляет их в `SETTINGS` таблицы); `0` вектороный индекс не принимает. Локально загружается
  подмножество: `prepare-data openai500k --rows 250000` — скачиваются только нужные parquet-файлы (по ~38,5k строк).

## Замечания по бинарю `s2` (проверено 2026-11-23)

- Литерал вектора запроса должен быть массивом Float: `[1,3,11]` парсится как `Array(UInt8)`,
  и индекс молча не используется (полный скан, нет событий `USearchSearch*`). `vec_literal`
  всегда печатает `1.`, `0.5`, `1e-07`.
- С `vector_search_with_rescoring = 0` (умолчание) и `hnsw`, и `pdx` возвращают неверные строки
  (recall@10 = 0, для LIMIT 100 приходит 61 строка). С `= 1` всё корректно; настройка зафиксирована
  в `machine_m4.yaml` как `required_settings` профиля.

## Структура пакета

```
vbench/cli.py         argparse-команды
vbench/config.py      загрузка YAML, пути, профили
vbench/server.py      config.xml, start/stop (pid-файл, SIGTERM), сброс кэшей
vbench/client.py      clickhouse-connect (HTTP) + clickhouse client (subprocess), проверка настроек, дампы
vbench/datasets.py    скачивание, hdf5/parquet -> npy, meta.json
vbench/schema.py      таблицы, загрузка, проверка, ADD/MATERIALIZE/DROP INDEX с замером
vbench/groundtruth.py GT-кэш, recall_at_k, recall_eps
vbench/scenarios.py   матрица YAML -> сценарии (scenarios.tsv)
vbench/runner.py      протокол измерений, runs.jsonl, канарейка, возобновляемость
vbench/metrics.py     квантили из query_log, парсер clickhouse-benchmark, строка результата, JSON-схема
vbench/aggregate.py   runs.jsonl -> scenarios.csv (медиана по повторам), recall.csv
vbench/plots.py       фигуры (matplotlib, PDF+PNG, фиксированные цвета методов)
vbench/tables.py      LaTeX-таблицы (booktabs)
vbench/validate.py    проверки V1-V10
env_snapshot.sh       снимок окружения (машина, компилятор, git, бинарь) -> run_meta.json
```
