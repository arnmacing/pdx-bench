# pdx-bench

Сборка ClickHouse с PDX-индексом (ветка `pdx-s3` форка [arnmacing/ClickHouse](https://github.com/arnmacing/ClickHouse))
и стенд для экспериментов. НИР, 3 семестр.

```
docker build -t pdx-ch .
docker run --rm pdx-ch clickhouse local --queries-file /bench/smoke.sql
```

`Jenkinsfile`: сборка образа, smoke-тест, затем `bench/ci_run.sh <CONFIG>` — поднимает данные (`prepare-data`,
повторно не грузит), гоняет `vbench run`, строит `aggregate` / `plot` / `tables`; в артефакты сборки идёт
`results/<run_id>` без `query_log`. Стадии идут в раннере `docker-builder` (docker-клиент + сокет хоста).
Тома: `pdx-datasets` (`/data`), `pdx-results` (`/results`: таблицы ClickHouse, результаты, логи) —
прерванный прогон продолжается со следующего запуска. Параметры: `CONFIG` (имя из `bench/configs`),
`CPUSET` и `MEMS` (ядра и NUMA-узел одного сокета).

Что нужно от сервера: том для ccache и датасетов между запусками, `--cpuset-cpus` на один сокет
во время замеров, `perf` с хоста для профилирования.
