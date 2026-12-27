pipeline {
    agent any

    parameters {
        string(name: 'CONFIG', defaultValue: 'lab_openai500k_s3_fixes', description: 'эксперимент из bench/configs, без .yaml; пусто — только проверки')
        string(name: 'CPUSET', defaultValue: '0-23', description: 'ядра одного сокета, см. lscpu')
        string(name: 'MEMS', defaultValue: '0', description: 'NUMA-узел того же сокета')
        choice(name: 'X86_ARCH_LEVEL', choices: ['3', '4', '2'], description: 'x86-64-v2 / v3 (AVX2) / v4 (AVX-512); должен поддерживаться CPU хоста')
        choice(name: 'SANITIZE', choices: ['', 'address,undefined', 'thread'], description: 'сборка с санитайзером: только проверки, без замеров')
    }

    options {
        disableConcurrentBuilds()   // одновременно только один прогон, иначе замеры шумят
    }

    stages {
        stage('build') {
            agent {
                docker {
                    image 'docker-builder'
                    reuseNode true
                    args '-u root --net="main_bridge" -v /var/run/docker.sock:/var/run/docker.sock'
                }
            }
            steps {
                sh "docker run --rm ubuntu:24.04 sh -c 'nproc; grep -m1 \"model name\" /proc/cpuinfo; grep -o -w -m1 -E \"avx2|avx512f|avx512vl\" /proc/cpuinfo | sort -u' || true"
                sh "docker build --build-arg X86_ARCH_LEVEL=${params.X86_ARCH_LEVEL} --build-arg SANITIZE=${params.SANITIZE ?: ''} -t pdx-ch ."
            }
        }

        stage('smoke') {
            agent {
                docker {
                    image 'docker-builder'
                    reuseNode true
                    args '-u root --net="main_bridge" -v /var/run/docker.sock:/var/run/docker.sock'
                }
            }
            steps {
                sh 'docker run --rm pdx-ch clickhouse local --queries-file /bench/smoke.sql'
            }
        }

        stage('check') {
            agent {
                docker {
                    image 'docker-builder'
                    reuseNode true
                    args '-u root --net="main_bridge" -v /var/run/docker.sock:/var/run/docker.sock'
                }
            }
            steps {
                sh """
                    set -e
                    name="pdx-check-\$(printf '%s' '${env.BUILD_TAG}' | tr -c 'A-Za-z0-9_.-' '-')"
                    docker rm -f "\$name" >/dev/null 2>&1 || true
                    rc=0
                    docker run --name "\$name" --cpuset-cpus ${params.CPUSET} --cpuset-mems ${params.MEMS} \\
                        pdx-ch bash /bench/ci_check.sh || rc=\$?
                    rm -rf check
                    docker cp "\$name":/out ./check || mkdir -p check
                    docker rm -f "\$name" >/dev/null
                    exit \$rc
                """
            }
        }

        stage('run') {
            when { expression { params.CONFIG && !params.SANITIZE } }
            agent {
                docker {
                    image 'docker-builder'
                    reuseNode true
                    args '-u root --net="main_bridge" -v /var/run/docker.sock:/var/run/docker.sock'
                }
            }
            steps {
                // -v ${WORKSPACE} тут не сработает (путь смотрит демон хоста), поэтому docker cp
                sh """
                    set -e
                    name="pdx-run-\$(printf '%s' '${env.BUILD_TAG}' | tr -c 'A-Za-z0-9_.-' '-')"
                    docker rm -f "\$name" >/dev/null 2>&1 || true
                    rc=0
                    docker run --name "\$name" \\
                        --cpuset-cpus ${params.CPUSET} --cpuset-mems ${params.MEMS} \\
                        -v pdx-datasets:/data \\
                        -v pdx-results:/results \\
                        pdx-ch bash /bench/ci_run.sh ${params.CONFIG} || rc=\$?
                    rm -rf results
                    docker cp "\$name":/out ./results || mkdir -p results
                    docker rm -f "\$name" >/dev/null
                    exit \$rc
                """
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'results/**, check/**', allowEmptyArchive: true
        }
    }
}
