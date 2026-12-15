pipeline {
    agent any

    parameters {
        string(name: 'CONFIG', defaultValue: 'lab_openai500k_s3', description: 'эксперимент из bench/configs, без .yaml')
        string(name: 'CPUSET', defaultValue: '0-23', description: 'ядра одного сокета, см. lscpu')
        string(name: 'MEMS', defaultValue: '0', description: 'NUMA-узел того же сокета')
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
                sh 'docker build -t pdx-ch .'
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

        stage('run') {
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
            archiveArtifacts artifacts: 'results/**', allowEmptyArchive: true
        }
    }
}
