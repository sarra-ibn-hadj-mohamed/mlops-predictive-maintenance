
// ============================================================
// TP6 - Etape 6 : Pipeline Jenkins CI/CD
// Projet : Maintenance predictive industrielle
// Responsable : Mohamed P2
// ============================================================

pipeline {

    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        IMAGE = 'ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance'
        PYTHON_IMAGE = 'python:3.13-slim'
    }

    stages {

        // 1. Installation des dependances

        stage('Installer') {

            steps {

                sh '''
                    docker run --rm \
                        --volumes-from jenkins \
                        -w "$WORKSPACE" \
                        "$PYTHON_IMAGE" \
                        sh -c '
                            python -m venv .venv
                            .venv/bin/python -m pip install --upgrade pip
                            .venv/bin/python -m pip install \
                                -r requirements.txt \
                                -r requirements-dev.txt \
                                -r api/model/requirements-model.txt
                        '
                '''
            }
        }

        // 2. Entrainement automatique du modele V3

        stage('Entrainer') {

            steps {

                sh '''
                    docker run --rm \
                        --volumes-from jenkins \
                        -w "$WORKSPACE" \
                        "$PYTHON_IMAGE" \
                        .venv/bin/python ci/entrainer_ci.py
                '''
            }
        }

        // 3. Execution des quatre tests pytest

        stage('Tests') {

            steps {

                sh '''
                    docker run --rm \
                        --volumes-from jenkins \
                        -w "$WORKSPACE" \
                        "$PYTHON_IMAGE" \
                        .venv/bin/python -m pytest \
                            tests/test_ci.py -v \
                            --junitxml=rapport-tests.xml
                '''
            }

            post {
                always {
                    junit 'rapport-tests.xml'
                }
            }
        }

        // 4. Construction de l'image Docker

        stage('Image Docker') {

            steps {

                sh '''
                    docker build \
                        -f docker/Dockerfile \
                        -t "$IMAGE:jenkins-$BUILD_NUMBER" \
                        .
                '''
            }
        }

        // 5. Publication GHCR uniquement sur develop

        stage('Publier sur GHCR') {

            when {
                branch 'develop'
            }

            steps {

                withCredentials([
                    usernamePassword(
                        credentialsId: 'github-pat',
                        usernameVariable: 'GH_USER',
                        passwordVariable: 'GH_TOKEN'
                    )
                ]) {

                    sh '''
                        set +x

                        export DOCKER_CONFIG="$(mktemp -d)"
                        trap 'rm -rf "$DOCKER_CONFIG"' EXIT

                        printf '%s' "$GH_TOKEN" | docker login ghcr.io \
                            -u "$GH_USER" \
                            --password-stdin

                        docker push "$IMAGE:jenkins-$BUILD_NUMBER"

                        docker logout ghcr.io
                    '''
                }
            }
        }
    }

    post {

        success {
            echo 'Pipeline termine avec succes'
        }

        failure {
            echo 'Echec du pipeline Jenkins'
        }
    }
}
