// Jenkins сам работает в контейнере, поэтому каждая стадия запускается в раннере `docker-builder`
// (в нём только docker-клиент), который через сокет хоста запускает уже наши контейнеры (docker-in-docker).
// Важно: пути в `-v` разрешает демон хоста, а не раннер, поэтому `-v ${WORKSPACE}/...` указал бы на
// несуществующий на хосте каталог. Результаты забираем из контейнера через `docker cp`: эта команда
// пишет файлы на стороне клиента, то есть в workspace раннера (общий с Jenkins благодаря reuseNode).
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
                    // тот же узел и тот же workspace, что у pipeline, а не новый узел
                    reuseNode true
                    args '-u root --net="main_bridge" -v /var/run/docker.sock:/var/run/docker.sock'
                }
            }
            steps {
                // контекст сборки клиент отправляет демону сам, так что путь workspace тут не важен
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
                // без --rm: после прогона копируем /results из контейнера в workspace и только потом удаляем его
                sh """
                    set -e
                    # BUILD_TAG может содержать '/' (папки Jenkins), а в имени контейнера он недопустим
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
