# Сборка ClickHouse с PDX-индексом + стенд для экспериментов.
# docker build -t pdx-ch .
# docker run --rm -it pdx-ch clickhouse local -q "select version()"

FROM ubuntu:24.04 AS build

ARG BRANCH=pdx-s3
# changing it also invalidates the cached clone layer; df832bc140c is the commit of the measurements in the report
ARG CH_COMMIT=88610950b2cb7fdbacddc2f5611549496671fa82
# 3 = AVX2 (default ClickHouse); lower it when the build host's /proc/cpuinfo has no avx2
ARG X86_ARCH_LEVEL=3
# address,undefined or thread; empty for measurements
ARG SANITIZE=

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    build-essential git cmake ninja-build ccache python3 nasm yasm gawk \
    wget lsb-release software-properties-common gnupg \
    && wget -qO- https://apt.llvm.org/llvm.sh | bash -s -- 21 \
    && rm -rf /var/lib/apt/lists/*

# как в docs: shallow clone + сабмодули через скрипт из репы
RUN git clone --depth 1 --branch $BRANCH https://github.com/arnmacing/ClickHouse.git /ClickHouse \
    && cd /ClickHouse && git fetch --depth 1 origin $CH_COMMIT && git checkout -q $CH_COMMIT \
    && for i in 1 2 3; do ./contrib/update-submodules.sh --max-procs 16 && break; [ $i = 3 ] && exit 1; sleep 30; done

WORKDIR /ClickHouse
ENV CC=clang-21 CXX=clang++-21 CCACHE_DIR=/ccache
RUN --mount=type=cache,target=/ccache \
    cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_PDX=ON -DENABLE_RUST=OFF -DENABLE_TESTS=ON \
        -DCOMPILER_CACHE=ccache \
        -DX86_ARCH_LEVEL=${X86_ARCH_LEVEL} \
        -DSANITIZE=${SANITIZE} \
    && ninja -C build clickhouse unit_tests_dbms \
    && mkdir /dist && cp build/programs/clickhouse build/src/unit_tests_dbms /dist \
    && strip --strip-debug /dist/*

RUN mkdir -p /ch-tests/queries/0_stateless /ch-tests/server \
    && cp tests/clickhouse-test /ch-tests \
    && cp -r tests/config /ch-tests \
    && cp tests/queries/shell_config.sh /ch-tests/queries \
    && cp tests/queries/0_stateless/*vector_s* /ch-tests/queries/0_stateless \
    && cp programs/server/config.xml programs/server/users.xml /ch-tests/server


FROM ubuntu:24.04

RUN apt-get update && apt-get install -y python3 python3-pip python3-jinja2 procps lsof \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /dist/ /usr/bin/
COPY --from=build /ch-tests /ch-tests

COPY bench /bench
RUN pip3 install --break-system-packages -r /bench/requirements.txt

WORKDIR /bench
ARG SANITIZE=
# clickhouse-test reads the time zone from TZ, the image has no /etc/localtime
ENV VBENCH_MACHINE=machine_docker SANITIZE=${SANITIZE} TZ=UTC
