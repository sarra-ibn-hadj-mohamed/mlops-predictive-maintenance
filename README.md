# MLOps — Predictive Maintenance

## Description du projet

Ce projet consiste à mettre en place une chaîne MLOps complète pour un modèle de classification permettant de prédire les pannes des machines industrielles.

## Membres du binôme

- Sarra IBN HADJ MOHAMED
- Mohamed

## Objectifs

- Entraînement d'un modèle de classification.
- Versionnage avec Git et GitHub.
- Suivi des expérimentations avec MLflow.
- Gestion des modèles avec MLflow Model Registry.
- Déploiement d'une API avec FastAPI.
- Conteneurisation avec Docker et Docker Compose.
- Automatisation CI/CD avec GitHub Actions et Jenkins.
- Déploiement avec Kubernetes (bonus).

## Dataset

AI4I 2020 Predictive Maintenance Dataset.

## Modèle

Random Forest Classifier.

## Technologies

Python, Scikit-learn, Pandas, Git, GitHub, MLflow, FastAPI, Pytest, Docker, GitHub Actions, GHCR, Jenkins et Kubernetes.

## Contexte académique

- École Polytechnique de Sousse
- Module : MLOps
- Année universitaire : 2026-2027

## Avancement du projet

### TP1 — Expérimentation Machine Learning

- [x] Récupération du dataset
- [x] Exploration des données
- [x] Prétraitement
- [x] Entraînement Random Forest V1
- [x] Entraînement Random Forest V2
- [x] Entraînement Random Forest V3
- [x] Comparaison des modèles
- [x] Sélection du meilleur modèle
- [x] Sauvegarde avec Joblib

Documentation détaillée : [TP1](docs/TP1.md)



## TP3 — MLflow Tracking

### Objectif

Intégrer MLflow pour assurer le suivi, la comparaison et la reproductibilité des expérimentations Machine Learning du projet de maintenance prédictive.

### Installation des dépendances

```bash
python -m pip install -r requirements.txt
```

### Exécution des expérimentations

Pour entraîner une version particulière :

```bash
python training/train.py --version V1
python training/train.py --version V2
python training/train.py --version V3
```

Pour entraîner les trois versions :

```bash
python training/train.py --version all
```

### Lancement de MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

Interface : http://127.0.0.1:5001

Nom de l'expérience : `predictive-maintenance`

### Résultats

| Version | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| V1 | 0.8565 | 0.1808 | 0.9118 | 0.3017 | 0.9429 |
| V2 | 0.9065 | 0.2531 | 0.8971 | 0.3948 | 0.9534 |
| V3 | 0.9660 | 0.5000 | 0.7206 | 0.5904 | 0.9652 |

### Meilleur modèle

Random Forest V3 est sélectionné selon le F1-score.

- Nombre d'arbres : 150
- Profondeur maximale : 10
- F1-score : 0.5904
- ROC-AUC : 0.9652

### Sélection automatique du meilleur modèle

```bash
python training/select_best_run.py
```

### Rechargement et validation

```bash
python training/load_best_model.py
```

Ces deux scripts nécessitent que les trois expérimentations soient disponibles dans la base MLflow locale.

### Documentation

- [Documentation du TP3](docs/TP3.md)
- [Sélection du meilleur modèle](docs/MODEL_SELECTION.md)
- [Questions de réflexion](docs/REFLEXION.md)

### Stockage des résultats

La base `mlflow.db` et les artefacts MLflow sont conservés localement et exclus du suivi Git.

Pour reproduire les résultats sur un autre ordinateur, il faut installer les dépendances et exécuter les trois expérimentations.

### Avancement du projet

- [x] TP1 — Développement du modèle Machine Learning
- [x] TP2 — Notions de Git et GitHub
- [x] TP3 — MLflow Tracking
- [ ] TP4 — Model Registry et API FastAPI
- [ ] TP5 — Docker et Docker Compose
- [ ] TP6 — CI/CD
- [ ] TP7 — Kubernetes (bonus)

## TP4 — MLflow Model Registry et API REST FastAPI

### Objectif

L'objectif du TP4 est de gérer les versions du modèle de maintenance prédictive avec MLflow Model Registry et de rendre le meilleur modèle accessible à travers une API REST développée avec FastAPI.

### 1. Modèle champion

| Caractéristique | Valeur |
|---|---|
| Dataset | AI4I 2020 Predictive Maintenance |
| Algorithme | Random Forest |
| Version d'entraînement | V3 |
| Nom dans le Registry | predictive-maintenance-model |
| Version Registry | 1 |
| Alias | champion |
| Nombre d'arbres | 150 |
| Profondeur maximale | 10 |
| Nombre de variables | 6 |

### 2. Architecture du TP4

```mermaid
flowchart TD
    A[Dataset AI4I 2020] --> B[Pretraitement et entrainement]
    B --> C[MLflow Tracking]
    C --> D[Selection du meilleur modele V3]
    D --> E[MLflow Model Registry]
    E --> F[Alias champion]
    F --> G[Exportation Joblib]
    G --> H[API FastAPI]
    I[Donnees JSON] --> J[Validation Pydantic]
    J --> H
    H --> K[Prediction et probabilite de panne]
    H --> L[Tests API]
```

### 3. MLflow Model Registry

Le meilleur modèle est enregistré dans MLflow Model Registry.

L'alias champion désigne la version officielle sélectionnée pour le déploiement.

Les scripts principaux sont :

- registry/register_model.py : enregistrement du modèle.
- registry/deplacer_alias.py : gestion des alias.
- registry/load_champion.py : chargement du modèle champion.
- registry/exporter_modele.py : exportation du pipeline.
- registry/verify_export.py : vérification de l'intégrité et des prédictions.

### 4. Installation des dépendances

```cmd
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt -r api/model/requirements-model.txt
```

Le fichier champion_model.joblib doit être disponible dans le dossier api/model avant le démarrage de l'API.

Ce fichier est obtenu par exportation du modèle champion ou par transfert de l'archive fournie par Mohamed.

### 5. Démarrage de l'API

Depuis la racine du projet :

```cmd
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

### 6. Endpoints disponibles

| Méthode | Endpoint | Description |
|---|---|---|
| GET | /health | Vérifier la disponibilité du service |
| POST | /predict | Prédire une panne industrielle |
| GET | /docs | Documentation Swagger UI |
| GET | /redoc | Documentation ReDoc |

Swagger UI : http://127.0.0.1:8000/docs

### 7. Exemple de données d'entrée

```json
{
    "type": "M",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0
}
```

L'API retourne la classe prédite, le statut de la machine, la probabilité de panne et les informations de version du modèle.

Les classes sont :

- 0 : aucune panne prédite.
- 1 : panne prédite.

### 8. Tests de l'API

Tests automatisés avec Pytest et FastAPI TestClient :

```cmd
python -m pytest -v
```

Tests HTTP avec Requests, lorsque le serveur Uvicorn est actif :

```cmd
python test_api.py
```

Les scénarios principaux concernent la disponibilité de l'API, les prédictions, la reproductibilité du modèle et la validation des données incorrectes.

### 9. Répartition du travail

| Membre | Responsabilités |
|---|---|
| Mohamed — P2 | Model Registry, gestion des versions et alias, chargement et exportation du modèle champion |
| Sarra — P1 | Récupération du modèle, développement FastAPI, validation Pydantic, tests et documentation |
| Sarra et Mohamed | Intégration Git et validation finale |

### 10. Documentation détaillée

- [MLflow Model Registry](docs/TP4_REGISTRY.md)
- [API REST et tests](docs/TP4_API.md)

### 11. Prochaine étape

Conteneurisation de l'API avec Docker et orchestration des services avec Docker Compose (TP5).


## TP5 — Docker et Docker Compose

### 1. Objectif

Conteneuriser notre API de maintenance prédictive afin de
garantir un environnement reproductible et de simplifier
son déploiement.

Le modèle Random Forest V3 sélectionné pendant le TP3
est réutilisé sans réentraînement.

### 2. Technologies utilisées

- Docker et Docker Compose
- Python 3.13
- FastAPI et Uvicorn
- MLflow 3.19.0
- SQLite
- GitHub Container Registry (GHCR)
- Docker Hub

### 3. Fichiers principaux

| Fichier | Rôle |
|---|---|
| docker/Dockerfile | Construction de l'image Docker |
| .dockerignore | Exclusion des fichiers inutiles |
| docker/docker-compose.yml | Orchestration de FastAPI et MLflow |
| docker/images.txt | Références des images publiées |
| api/model_service.py | Chargement local ou distant du modèle |
| registry/register_docker_model.py | Enregistrement du champion dans MLflow Docker |
| test_api.py | Validation des endpoints de l'API |

### 4. Construction de l'image Docker

Le modèle champion exporté pendant le TP4 doit être
disponible dans api/model/champion_model.joblib.

Depuis la racine du projet :

```cmd
docker build -f docker/Dockerfile -t mlops-predictive-maintenance:v1 .
```

### 5. Exécution de l'API seule

```cmd
docker run -d --name predictive-maintenance-api -p 127.0.0.1:8000:8000 mlops-predictive-maintenance:v1
```

L'API charge le modèle Joblib local intégré dans l'image.

- Swagger : http://127.0.0.1:8000/docs
- Health : http://127.0.0.1:8000/health

Validation :

```cmd
python test_api.py
```

Arrêt du conteneur :

```cmd
docker stop predictive-maintenance-api
docker rm predictive-maintenance-api
```

### 6. Publication de l'image Docker

L'image Docker a été publiée sur deux registres :

- GHCR :
  ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance:v1

- Docker Hub :
  sarrahaj/mlops-predictive-maintenance:v1

Les références sont conservées dans docker/images.txt.

### 7. Architecture Docker Compose

Docker Compose orchestre deux services :

- api : API FastAPI accessible sur le port 8000.
- mlflow : serveur MLflow accessible sur le port 5000.

Les deux services communiquent via le réseau interne Docker.

L'API utilise les variables d'environnement suivantes :

- MLFLOW_TRACKING_URI=http://mlflow:5000
- MODEL_URI=models:/predictive-maintenance-model@champion

Le volume mlflow_data conserve la base SQLite et les
artefacts du serveur MLflow.

### 8. Démarrage de Docker Compose

Les commandes suivantes supposent que l'image Docker
locale mlops-predictive-maintenance:v1 est disponible.

Démarrer uniquement MLflow :

```cmd
docker compose -f docker/docker-compose.yml up -d --no-build mlflow
```

Attendre que le service soit healthy.

Enregistrer le modèle champion existant dans le Registry :

```cmd
python registry/register_docker_model.py
```

Démarrer les deux services :

```cmd
docker compose -f docker/docker-compose.yml up -d --no-build
```

Vérifier leur état :

```cmd
docker compose -f docker/docker-compose.yml ps
```

### 9. Modèle déployé

| Caractéristique | Valeur |
|---|---|
| Algorithme | Random Forest |
| Version d'entraînement | V3 |
| Registered Model | predictive-maintenance-model |
| Version Registry | 1 |
| Alias | champion |
| n_estimators | 150 |
| max_depth | 10 |
| F1-score | 0.5904 |
| Accuracy | 0.9660 |
| ROC-AUC | 0.9652 |

Les métriques proviennent des expérimentations précédentes.
Aucun nouvel entraînement n'a été effectué pendant le TP5.

### 10. Validation de l'API

```cmd
curl.exe http://127.0.0.1:8000/health
python test_api.py
```

Résultats :

- Chargement du modèle champion depuis MLflow : réussi.
- Tests API : 7/7 réussis.
- Taux de réussite : 100 %.

### 11. Persistance des données MLflow

```cmd
docker compose -f docker/docker-compose.yml down
docker compose -f docker/docker-compose.yml up -d --no-build
```

Après la recréation des conteneurs, le modèle champion,
son alias et ses artefacts restent disponibles.

Les sept tests API réussissent sans réenregistrement
ni réentraînement du modèle.

L'option -v ne doit pas être utilisée avec docker compose
down, car elle supprimerait le volume persistant.

### 12. Répartition du travail

| Membre | Travail réalisé |
|---|---|
| Sarra P1 | Configuration API, Dockerfile, construction, tests et publication de l'image Docker |
| Mohamed P2 | Docker Compose, Registry MLflow Docker, validation, persistance et documentation |

### 13. Conclusion

Le TP5 a permis de conteneuriser notre API et de mettre
en place un environnement composé de FastAPI et MLflow.

Le modèle champion est accessible depuis le Registry
MLflow et les données sont conservées grâce à un volume
persistant.

Cette architecture prépare le projet à l'automatisation
CI/CD du TP6.



---

## TP6 — Intégration et livraison continues (CI/CD)

### 1. Objectif

Automatiser l'entraînement du modèle de maintenance prédictive,
les tests de l'API FastAPI, la construction de l'image Docker
et sa publication sur GitHub Container Registry (GHCR).

Deux solutions CI/CD sont utilisées :

- GitHub Actions.
- Jenkins avec Docker, Blue Ocean, ngrok et webhook GitHub.

### 2. Architecture de la chaîne CI/CD

```mermaid
flowchart TD
    A[Developpeurs Sarra et Mohamed] --> B[Git push]
    B --> C[Depot GitHub]

    C --> D[GitHub Actions]
    C --> E[Webhook GitHub]
    E --> F[Ngrok HTTPS]
    F --> G[Jenkins]

    D --> H[Installation Python 3.13]
    G --> H

    H --> I[Entrainement Random Forest V3]
    I --> J[Tests automatiques pytest]
    J --> K{Tests reussis ?}

    K -->|Non| L[Arret du pipeline]
    K -->|Oui| M[Construction image Docker]

    M --> N{Branche develop ?}
    N -->|Non| O[Fin du pipeline]
    N -->|Oui| P[Publication GHCR]

    P --> Q[Docker Pull]
    Q --> R[Conteneur FastAPI]
    R --> S[Health et Predict]
```

### 3. Préparation automatique du modèle

Le script `ci/entrainer_ci.py` permet de préparer automatiquement
le modèle Random Forest V3 dans un environnement CI.

Configuration du modèle :

- Algorithme : RandomForestClassifier.
- Nombre d'arbres : 150.
- Profondeur maximale : 10.
- Nombre de variables d'entrée : 6.
- Dataset : AI4I 2020 Predictive Maintenance.

Le modèle est généré automatiquement pendant le pipeline.
Le fichier Joblib n'est pas stocké dans Git.

Commande :

```bash
python ci/entrainer_ci.py
```

### 4. Tests automatiques

Le fichier `tests/test_ci.py` utilise pytest et FastAPI TestClient.

Les quatre tests vérifient :

1. Le fonctionnement de l'endpoint /health.
2. La prédiction pour une machine normale.
3. La prédiction pour une machine en panne.
4. Le rejet des données invalides.

Commande :

```bash
python -m pytest tests/test_ci.py -v
```

Résultat : les quatre tests ont été validés.

### 5. GitHub Actions

Le workflow est défini dans :

`.github/workflows/ci.yml`

Il automatise :

- L'installation des dépendances.
- L'entraînement du modèle.
- L'exécution des tests pytest.
- La construction de l'image Docker.
- La publication sur GHCR depuis develop.

La validation rouge/vert a permis de vérifier qu'un échec
des tests bloque la construction et la publication de l'image.

Image publiée :

`ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance:latest`

La publication et le démarrage du conteneur ont été validés.
L'API répond correctement sur /health.

### 6. Jenkins

Jenkins est exécuté dans un conteneur Docker.

Fichiers de configuration :

- `jenkins/Dockerfile`
- `jenkins/plugins.txt`
- `jenkins/docker-compose.yml`
- `Jenkinsfile`

Démarrage :

```bash
docker compose -f jenkins/docker-compose.yml up -d --build
```

Interfaces locales :

- Jenkins : http://localhost:8081/
- Blue Ocean : http://localhost:8081/blue

Le Jenkinsfile contient cinq stages :

1. Installer.
2. Entrainer.
3. Tests.
4. Image Docker.
5. Publier sur GHCR.

Python 3.13 est utilisé dans un conteneur dédié afin
de garantir la compatibilité des dépendances du projet.

Le pipeline multibranche est configuré pour détecter
les branches autorisées contenant un Jenkinsfile.

La publication GHCR est exécutée uniquement sur develop.

### 7. Déclenchement automatique par webhook

Ngrok permet de rendre Jenkins temporairement accessible
depuis GitHub via un tunnel HTTPS.

Commande :

```bash
ngrok http 8081
```

Configuration du webhook :

- Payload URL : https://ADRESSE-NGROK/github-webhook/
- Content-Type : application/json.
- Événement : push.
- Vérification SSL : activée.

Le déclenchement automatique a été validé par un commit
vide suivi d'un git push.

Les événements ping et push ont reçu une réponse HTTP 200.

Jenkins a automatiquement exécuté le pipeline sans
intervention manuelle.

### 8. Publication des images Docker

GitHub Container Registry :

`ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance`

Tags utilisés :

- `latest` : publication par GitHub Actions.
- `jenkins-<BUILD_NUMBER>` : publication par Jenkins.

La publication GitHub Actions est validée.

La publication Jenkins sera validée après la fusion
finale du Jenkinsfile dans develop.

La publication automatique des images Docker sur GHCR
a été validée avec les deux solutions CI/CD :

- GitHub Actions : `latest`
- Jenkins : `jenkins-1`

Le pipeline Jenkins a été déclenché automatiquement
par un push sur la branche develop.

Les cinq stages du pipeline sont validés :

- Installer.
- Entrainer.
- Tests.
- Image Docker.
- Publier sur GHCR.

L'image Docker publiée par Jenkins a été téléchargée
et exécutée avec succès.

L'intégrité SHA-256 du modèle Random Forest V3 est validée.
L'endpoint /health retourne HTTP 200.

Les sept tests HTTP ont été validés avec les références
correspondant au modèle généré par le pipeline CI/CD.

Résultat final : 7/7 tests réussis (100 %).


### 10. Sécurité

Les jetons GitHub et ngrok ne sont jamais enregistrés
dans le dépôt Git.

Les identifiants GitHub sont stockés dans Jenkins Credentials.

Le webhook sans secret est limité à l'environnement pédagogique.

Le montage du socket Docker donne des privilèges importants
à Jenkins et doit être réservé aux environnements de confiance.

Le tunnel ngrok est arrêté après les validations.


### 9. Résultats de validation


| Vérification | Résultat |
|---|---|
| Entraînement automatique V3 | Validé |
| Quatre tests pytest | Validés |
| GitHub Actions | Validé |
| Validation rouge/vert | Validée |
| Construction Docker | Validée |
| Publication GHCR par GitHub Actions | Validée |
| API depuis l'image GHCR | Validée |
| Pipeline Jenkins dans Blue Ocean | Validé |
| Webhook ping HTTP 200 | Validé |
| Webhook push HTTP 200 | Validé |
| Déclenchement automatique Jenkins | Validé |
| Publication GHCR par Jenkins | Validée |
| Image Docker jenkins-1 | Validée |
| Intégrité SHA-256 du modèle | Validée |
| Tests HTTP de l'image Jenkins | 7/7 - 100 % |



### 11. Répartition du travail

| Membre | Travail réalisé |
|---|---|
| Sarra P1 | Entraînement CI, tests pytest, GitHub Actions et publication GHCR |
| Mohamed P2 | Jenkins, Jenkinsfile, Blue Ocean, ngrok, webhook et documentation |
| Binôme | Préparation de l'environnement et intégration finale |


## TP7 — Déploiement et orchestration avec Kubernetes

### Objectif

Déployer notre API de maintenance prédictive industrielle dans un cluster Kubernetes local avec Minikube, afin d'assurer la disponibilité, la scalabilité, l'auto-réparation et la mise à jour progressive de l'application.

### Technologies utilisées

- Kubernetes
- Minikube
- kubectl
- Docker
- FastAPI
- Random Forest — modèle V3
- Git et GitHub

### Architecture Kubernetes

```mermaid
flowchart TD
    C[Client Python / HTTP] --> S[Service NodePort 30080]
    S --> P1[Pod 1 - FastAPI + RF V3]
    S --> P2[Pod 2 - FastAPI + RF V3]
    D[Deployment - 2 replicas] --> P1
    D --> P2
    CM[ConfigMap - MODEL_URI] --> P1
    CM --> P2
```

L'ensemble des ressources est déployé dans le namespace `predictive-maintenance`.

### Structure des fichiers

```text
k8s/
├── demo/
│   └── pod.yaml
├── configmap.yaml
├── deployment.yaml
└── service.yaml

client_k8s.py
docs/tp7_reflexion.md
```

### Configuration du déploiement

| Paramètre | Valeur |
|---|---|
| Namespace | predictive-maintenance |
| Deployment | maintenance-api |
| ConfigMap | maintenance-config |
| Service | maintenance-service |
| Type de Service | NodePort |
| Nombre de réplicas | 2 |
| Image finale | mlops-predictive-maintenance:2.0 |
| Port API | 8000 |
| NodePort | 30080 |
| Readiness Probe | /health |
| Liveness Probe | /health |
| Stratégie | RollingUpdate |
| maxSurge | 1 |
| maxUnavailable | 0 |
| CPU request | 100m |
| CPU limit | 500m |
| Mémoire request | 256Mi |
| Mémoire limit | 1Gi |

### Démarrage du cluster

```bash
minikube start --driver=docker --cpus=2 --memory=2200
kubectl get nodes
kubectl create namespace predictive-maintenance
kubectl config set-context --current --namespace=predictive-maintenance
```

### Préparation des images

```bash
docker pull ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance:jenkins-1
docker tag ghcr.io/sarra-ibn-hadj-mohamed/mlops-predictive-maintenance:jenkins-1 mlops-predictive-maintenance:1.0
docker tag mlops-predictive-maintenance:1.0 mlops-predictive-maintenance:2.0
minikube image load mlops-predictive-maintenance:1.0
minikube image load mlops-predictive-maintenance:2.0
```

Les deux tags utilisent la même image applicative et le même modèle V3 pour démontrer le mécanisme de mise à jour Kubernetes sans nouvel entraînement.

### Déploiement de l'application

```bash
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl rollout status deployment/maintenance-api
kubectl get pods
kubectl get deployments
kubectl get services
```

### Accès à l'API

```bash
minikube service maintenance-service -n predictive-maintenance --url
```

Sous Windows avec le driver Docker, le terminal du tunnel doit rester ouvert.

Dans un autre terminal, utiliser l'URL retournée pour accéder à l'endpoint `/health` ou envoyer des prédictions à `/predict`.

### Test de répartition des requêtes

Depuis CMD Windows :

```cmd
kubectl exec -i deployment/maintenance-api -- python - http://maintenance-service:8000 < client_k8s.py
```

Vérification des logs :

```bash
kubectl logs -l app=predictive-maintenance --prefix=true --tail=200
```

### Rolling Update et Rollback

La mise à jour de l'image 1.0 vers 2.0 a été réalisée progressivement avec deux réplicas et des sondes de disponibilité.

Une mise à jour volontairement incorrecte a ensuite été testée :

```bash
kubectl set image deployment/maintenance-api api=mlops-predictive-maintenance:9.9
kubectl get pods
kubectl rollout undo deployment/maintenance-api
kubectl rollout status deployment/maintenance-api
```

Le Rollback permet de restaurer la version fonctionnelle 2.0.

### Scaling et auto-réparation

```bash
kubectl scale deployment maintenance-api --replicas=4
kubectl get pods
```

La suppression manuelle d'un Pod entraîne automatiquement la création d'un nouveau Pod par le Deployment.

Retour à la configuration initiale :

```bash
kubectl apply -f k8s/deployment.yaml
kubectl get deployments
```

### Résultats de validation

| Test | Résultat |
|---|---|
| Cluster Minikube opérationnel | Validé |
| Pod simple créé puis supprimé | Validé |
| ConfigMap utilisé | Validé |
| Deployment avec deux réplicas | Validé |
| Service NodePort | Validé |
| Vingt requêtes HTTP 200 | Validé |
| Répartition entre les Pods | Validée |
| Rolling Update 1.0 vers 2.0 | Validé |
| Rollback après erreur 9.9 | Validé |
| Scaling de 2 à 4 Pods | Validé |
| Auto-réparation | Validée |
| Retour à deux Pods | Validé |
| Diagnostic et correction CrashLoopBackOff | Validés |
| Diagnostic et correction readinessProbe | Validés |

### Répartition du travail

| Membre | Responsabilités |
|---|---|
| Sarra P1 | Cluster, Pod simple, ConfigMap, Deployment, Service et tests API |
| Mohamed P2 | Rolling Update, Rollback, scaling, auto-réparation, dépannage et documentation |
| Binôme | Intégration Git et validation finale |

### Arrêt du cluster

Après la validation finale :

```bash
kubectl delete namespace predictive-maintenance
minikube stop
```

### Conclusion

Ce TP complète notre chaîne MLOps en ajoutant une couche d'orchestration Kubernetes. Notre API de maintenance prédictive bénéficie désormais de la réplication, de la répartition de charge, de l'auto-réparation et des mécanismes de mise à jour progressive et de retour arrière.