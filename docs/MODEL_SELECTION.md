# Sélection du meilleur modèle — TP3 MLflow

## 1. Objectif

Comparer les trois expérimentations Random Forest enregistrées dans MLflow et sélectionner le modèle le plus performant pour la prédiction des pannes industrielles.

## 2. Résultats des expérimentations

| Métrique | V1 | V2 | V3 |
|---|---:|---:|---:|
| Accuracy | 0.8565 | 0.9065 | 0.9660 |
| Precision | 0.1808 | 0.2531 | 0.5000 |
| Recall | 0.9118 | 0.8971 | 0.7206 |
| F1-score | 0.3017 | 0.3948 | 0.5904 |
| ROC-AUC | 0.9429 | 0.9534 | 0.9652 |
| Training time (s) | 0.3286 | 0.4711 | 0.7520 |

## 3. Critère de sélection

Le F1-score a été choisi comme métrique principale en raison du déséquilibre des classes du dataset AI4I 2020.

Cette métrique permet de rechercher un compromis entre la détection des pannes réelles et la limitation des fausses alertes.

En cas d'égalité, le Recall puis le ROC-AUC sont utilisés comme critères secondaires.

## 4. Modèle sélectionné

Le modèle Random Forest V3 est sélectionné avec les hyperparamètres suivants :

- n_estimators : 150
- max_depth : 10
- random_state : 42
- class_weight : balanced
- n_jobs : -1

V3 obtient le meilleur F1-score (0.5904), la meilleure Precision (0.5000) et le meilleur ROC-AUC (0.9652).

## 5. Automatisation

Le script `training/select_best_run.py` permet de récupérer les runs valides depuis MLflow, de les classer et de sélectionner automatiquement le meilleur run.

Commande d'exécution :

```bash
python training/select_best_run.py
```

## 6. Limites

Malgré ses performances, V3 présente un Recall inférieur à celui de V1 et V2. Environ 27,94 % des pannes réelles ne sont pas détectées.

Une validation supplémentaire sur des données indépendantes et une optimisation du seuil de classification seront nécessaires avant une utilisation industrielle réelle.

## 7. Conclusion

Random Forest V3 est retenu pour la suite du projet MLOps selon le critère F1-score.

Le modèle sera rechargé depuis MLflow lors de la prochaine étape, puis préparé pour son intégration dans le Model Registry et son déploiement via une API.