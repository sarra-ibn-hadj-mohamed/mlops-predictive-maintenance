# TP3 — MLflow Tracking

## 1. Présentation du projet

Ce projet porte sur la maintenance prédictive des machines industrielles à partir du dataset AI4I 2020.

L'objectif du TP3 est d'intégrer MLflow afin d'assurer le suivi, la comparaison, la traçabilité et la reproductibilité des expérimentations Machine Learning réalisées pendant le TP1.

## 2. Membres du binôme

| Membre | Responsabilités |
|---|---|
| Sarra — P1 | Installation, configuration de MLflow, développement du script d'entraînement, expérimentation V1 et documentation finale |
| Mohamed — P2 | Expérimentations V2 et V3, visualisation, comparaison, sélection et rechargement du meilleur modèle |

## 3. Technologies utilisées

- Python
- Pandas et NumPy
- Scikit-learn
- Matplotlib
- MLflow Tracking
- SQLite
- Git et GitHub
- Visual Studio Code

## 4. Dataset

Le dataset AI4I 2020 contient 10 000 observations.

- Machines sans panne : 9 661
- Machines en panne : 339
- Variables explicatives : 6
- Variable cible : Machine failure
- Données d'entraînement : 80 %
- Données de test : 20 %
- Random state : 42

Le déséquilibre des classes justifie l'utilisation du F1-score comme métrique principale.

## 5. Configuration de MLflow

MLflow est configuré avec une base de données SQLite locale.

- Nom de l'expérience : `predictive-maintenance`
- Backend Store : `sqlite:///mlflow.db`
- Stockage des artefacts : stockage local MLflow
- Interface utilisateur : `http://127.0.0.1:5001`

Le port 5001 est utilisé pour éviter un conflit avec une autre application utilisant le port 5000.

## 6. Expérimentations

Trois configurations Random Forest ont été enregistrées dans MLflow.

| Paramètre | V1 | V2 | V3 |
|---|---:|---:|---:|
| n_estimators | 50 | 100 | 150 |
| max_depth | 3 | 5 | 10 |
| random_state | 42 | 42 | 42 |
| class_weight | balanced | balanced | balanced |
| n_jobs | -1 | -1 | -1 |

Chaque run contient les hyperparamètres, les métriques, le pipeline entraîné, la signature du modèle, les informations de reproductibilité et les graphiques d'évaluation.

## 7. Résultats

| Métrique | V1 | V2 | V3 |
|---|---:|---:|---:|
| Accuracy | 0.8565 | 0.9065 | 0.9660 |
| Precision | 0.1808 | 0.2531 | 0.5000 |
| Recall | 0.9118 | 0.8971 | 0.7206 |
| F1-score | 0.3017 | 0.3948 | 0.5904 |
| ROC-AUC | 0.9429 | 0.9534 | 0.9652 |
| Training time (s) | 0.3286 | 0.4711 | 0.7520 |

### Interface MLflow

![Expérimentations MLflow](screenshots/tp3/01_mlflow_runs.png)

### Comparaison des expérimentations

![Parallel Coordinates](screenshots/tp3/02_parallel_coordinates.png)

![Scatter Plot](screenshots/tp3/03_scatter_plot.png)

## 8. Sélection du meilleur modèle

Random Forest V3 est sélectionné selon le F1-score.

Il présente le meilleur compromis entre la détection des pannes et la limitation des fausses alertes parmi les trois configurations étudiées.

Le script `training/select_best_run.py` automatise cette sélection.

![Meilleur run](screenshots/tp3/06_best_run.png)

Pour plus de détails, consulter [MODEL_SELECTION.md](MODEL_SELECTION.md).

### Matrice de confusion

![Matrice de confusion V3](screenshots/tp3/04_confusion_matrix_v3.png)

### Courbe ROC

![Courbe ROC V3](screenshots/tp3/05_roc_curve_v3.png)

## 9. Rechargement et validation du modèle

Le script `training/load_best_model.py` récupère automatiquement le meilleur modèle depuis MLflow sans effectuer de nouvel entraînement.

Les vérifications réalisées concernent :

- La structure du pipeline.
- Les hyperparamètres du classificateur.
- L'empreinte SHA-256 du dataset.
- Les métriques enregistrées dans MLflow.
- La prédiction sur une nouvelle observation.

![Validation du modèle rechargé](screenshots/tp3/07_model_reload_validation.png)

## 10. Test de prédiction

Une nouvelle observation a été utilisée pour tester le modèle rechargé.

| Variable | Valeur |
|---|---|
| Type | M |
| Air temperature [K] | 300.5 |
| Process temperature [K] | 310.2 |
| Rotational speed [rpm] | 1450 |
| Torque [Nm] | 42.5 |
| Tool wear [min] | 120 |

Résultat obtenu :

- Classe prédite : 0
- Résultat : Aucune panne prédite
- Probabilité estimée de panne : 0.76 %
- Probabilité estimée sans panne : 99.24 %

![Prédiction sur une nouvelle machine](screenshots/tp3/08_new_machine_prediction.png)

## 11. Scripts développés

| Script | Description |
|---|---|
| training/train.py | Entraînement et enregistrement des runs |
| training/select_best_run.py | Comparaison et sélection du meilleur run |
| training/load_best_model.py | Rechargement, évaluation et prédiction |

## 12. Collaboration avec Git et GitHub

Deux branches ont été utilisées :

- `feature/tp3-mlflow-tracking`
- `feature/tp3-mlflow-experiments`

Les scripts, les documents et les captures d'écran sont versionnés.

Les environnements virtuels, les bases de données MLflow et les artefacts générés localement sont exclus du suivi Git.

## 13. Limites

- Les résultats MLflow sont stockés localement sur chaque ordinateur.
- Le modèle V3 ne détecte pas toutes les pannes.
- Les probabilités estimées ne sont pas nécessairement calibrées.
- La sélection du modèle devra être confirmée sur des données indépendantes avant une utilisation industrielle.
- La reproductibilité complète de l'environnement sera améliorée avec Docker.

## 14. Conclusion

Le TP3 nous a permis de mettre en place un système de suivi des expérimentations Machine Learning avec MLflow.

Les trois modèles ont été comparés, le meilleur modèle a été sélectionné automatiquement et son rechargement a été validé.

La prochaine étape consiste à intégrer ce modèle dans le Model Registry et à développer une API de prédiction avec FastAPI.