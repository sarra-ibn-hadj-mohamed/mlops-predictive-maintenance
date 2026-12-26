# TP1 — Expérimentation et sélection du modèle de maintenance prédictive

## 1. Présentation du projet

Ce projet consiste à développer une solution de maintenance prédictive permettant de détecter les risques de panne des machines industrielles.

Le TP1 représente la première phase du projet MLOps. Il porte sur l'exploration des données, le prétraitement, l'entraînement, l'évaluation et la sauvegarde d'un modèle de Machine Learning.

## 2. Objectifs

- Explorer et comprendre les données industrielles.
- Préparer les données pour l'apprentissage automatique.
- Entraîner trois versions du modèle Random Forest.
- Comparer les performances des expérimentations.
- Sélectionner le meilleur modèle.
- Sauvegarder le pipeline avec Joblib.
- Assurer la collaboration et le versionnement avec Git et GitHub.

## 3. Dataset

**Nom :** AI4I 2020 Predictive Maintenance Dataset

**Source :** UCI Machine Learning Repository

**Nombre d'observations :** 10 000

**Variable cible :** Machine failure

- Classe 0 : fonctionnement normal — 9 661 observations.
- Classe 1 : panne — 339 observations.

### Variables explicatives

| Variable | Description |
|---|---|
| Type | Type de machine |
| Air temperature [K] | Température de l'air |
| Process temperature [K] | Température du processus |
| Rotational speed [rpm] | Vitesse de rotation |
| Torque [Nm] | Couple mécanique |
| Tool wear [min] | Usure de l'outil |

## 4. Exploration et prétraitement

Les principales opérations réalisées sont :

- Analyse de la structure du dataset.
- Vérification des valeurs manquantes et des doublons.
- Analyse de la distribution des variables.
- Analyse du déséquilibre des classes.
- Suppression des identifiants et des variables susceptibles de provoquer une fuite de données.
- Encodage de la variable catégorielle Type avec OneHotEncoder.
- Séparation stratifiée des données : 80 % pour l'entraînement et 20 % pour le test.
- Construction d'un pipeline Scikit-learn intégrant le prétraitement et le modèle.

## 5. Expérimentations

Trois configurations de Random Forest ont été entraînées.

| Paramètre | V1 | V2 | V3 |
|---|---:|---:|---:|
| n_estimators | 50 | 100 | 150 |
| max_depth | 3 | 5 | 10 |
| random_state | 42 | 42 | 42 |
| class_weight | balanced | balanced | balanced |

## 6. Résultats expérimentaux

| Métrique | V1 | V2 | V3 |
|---|---|---|---|
| Accuracy | [Valeur] | [Valeur] | [Valeur] |
| Precision | [Valeur] | [Valeur] | [Valeur] |
| Recall | [Valeur] | [Valeur] | [Valeur] |
| F1-score | [Valeur] | [Valeur] | [Valeur] |
| ROC-AUC | [Valeur] | [Valeur] | [Valeur] |
| Training time (s) | [Valeur] | [Valeur] | [Valeur] |

Les modèles ont également été comparés à l'aide de graphiques de performances, de courbes ROC et de matrices de confusion.

## 7. Sélection du meilleur modèle

Le F1-score a été retenu comme critère principal en raison du déséquilibre des classes.

Le Recall et le ROC-AUC constituent les critères secondaires de sélection.

**Meilleur modèle :** [Version sélectionnée]

**F1-score :** [Valeur]

**Recall :** [Valeur]

**ROC-AUC :** [Valeur]

## 8. Sauvegarde du modèle

Le meilleur pipeline a été sauvegardé avec Joblib.

Chemin de sauvegarde : `api/model/best_model.joblib`

Les opérations suivantes ont été validées :

- Sauvegarde du pipeline complet.
- Chargement du modèle sans réentraînement.
- Comparaison des prédictions avant et après sauvegarde.
- Évaluation du modèle chargé.
- Simulation d'une nouvelle prédiction.

Le fichier Joblib est généré localement et exclu du versionnement Git.

## 9. Technologies utilisées

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
- Visual Studio Code
- Git et GitHub

## 10. Répartition du travail

| Tâche | Responsable |
|---|---|
| Initialisation du projet | Sarra et Mohamed |
| Récupération du dataset | Sarra |
| Exploration des données | Sarra |
| Prétraitement | Sarra |
| Random Forest V1 | Sarra |
| Random Forest V2 | Mohamed |
| Random Forest V3 | Mohamed |
| Comparaison des modèles | Mohamed |
| Sauvegarde avec Joblib | Mohamed |
| Documentation | Sarra |
| Validation finale | Sarra et Mohamed |

## 11. Gestion des branches Git

- main : branche principale du projet.
- develop : branche d'intégration.
- feature/tp1-data : préparation des données et première expérimentation.
- feature/tp1-experiments : expérimentations complémentaires, comparaison et sauvegarde du modèle.

## 12. Limites et améliorations

Le dataset présente un déséquilibre important entre les classes.

La comparaison et la sélection des modèles sur le jeu de test constituent une simplification pédagogique. Une validation croisée sur les données d'entraînement permettrait d'obtenir une évaluation finale plus rigoureuse.

L'harmonisation des versions Python et des dépendances permettra également d'améliorer la reproductibilité des expérimentations.

## 13. Conclusion

Le TP1 a permis de construire, comparer et sauvegarder un pipeline de Machine Learning pour la maintenance prédictive.

Le modèle sélectionné constitue une première base pour les prochaines phases du projet MLOps, notamment le suivi des expérimentations, la gestion des versions des modèles, le déploiement et l'automatisation.