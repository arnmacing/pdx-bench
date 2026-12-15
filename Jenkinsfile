pipeline {
    agent any

    parameters {
        string(name: 'CONFIG', defaultValue: 'configs/stage3_pilot.yaml', description: 'какой эксперимент гонять (пока не используется, см. README)')
        string(name: 'CPUSET', defaultValue: '0-23', description: 'ядра одного сокета, см. lscpu')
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
                        --cpuset-cpus ${params.CPUSET} --cpuset-mems 0 \\
                        -v pdx-datasets:/data \\
                        pdx-ch clickhouse local --queries-file /bench/smoke.sql || rc=\$?
                    rm -rf results
                    docker cp "\$name":/results ./results || mkdir -p results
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
