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