# TP4 — MLflow Model Registry

## 1. Informations générales

- Projet : Maintenance prédictive industrielle
- Dataset : AI4I 2020
- Module : MLOps
- Responsable : Mohamed (P2)
- Branche : feature/tp4-registry

## 2. Objectif

L'objectif de cette partie est d'enregistrer le meilleur modèle obtenu pendant le TP3 dans MLflow Model Registry afin d'assurer sa traçabilité, son versionnage et sa future mise en production.

## 3. Sélection du meilleur modèle

Le modèle Random Forest V3 a été sélectionné selon le F1-score obtenu pendant les expérimentations du TP3.

| Paramètre | Valeur |
|---|---|
| Algorithme | RandomForestClassifier |
| n_estimators | 150 |
| max_depth | 10 |
| Nombre de features | 6 |

### Performances

| Métrique | Résultat |
|---|---|
| Accuracy | 0.9660 |
| Precision | 0.5000 |
| Recall | 0.7206 |
| F1-score | 0.5904 |
| ROC-AUC | 0.9652 |

## 4. Enregistrement dans Model Registry

Le script `registry/register_model.py` permet de sélectionner automatiquement le meilleur run et d'enregistrer le pipeline entraîné dans MLflow Model Registry.

- Nom du modèle : predictive-maintenance-model
- Version d'entraînement : V3
- Version Registry : 1
- Statut : READY
- Tracking URI : sqlite:///mlflow.db

Le script évite également les enregistrements successifs en double du même run.

![Enregistrement du modèle](screenshots/tp4/01_model_registration.png)

## 5. Exploration de MLflow Model Registry

### 5.1. Liste des modèles enregistrés

![Modèles enregistrés](screenshots/tp4/02_registered_models.png)

### 5.2. Informations générales du modèle

![Informations du modèle](screenshots/tp4/03_registered_model_details.png)

### 5.3. Version du modèle

![Version du modèle](screenshots/tp4/04_model_version_details.png)

### 5.4. Métadonnées et tags

Les tags permettent d'identifier le dataset, l'algorithme, les hyperparamètres, les performances et le run source du modèle.

![Tags du modèle](screenshots/tp4/05_model_version_tags.png)

## 6. Traçabilité

Le modèle enregistré est associé au run d'origine du TP3. Cette association permet de retrouver les paramètres, les métriques et les artefacts utilisés pendant l'entraînement.

![Run source](screenshots/tp4/06_model_source_run.png)

## 7. Artefacts du modèle

MLflow conserve le pipeline entraîné, ses métadonnées et les informations nécessaires à la reconstruction de son environnement d'exécution.

![Artefacts](screenshots/tp4/07_model_artifacts.png)

## 8. Conclusion

L'utilisation de MLflow Model Registry permet de centraliser la gestion des modèles, d'assurer leur traçabilité et de faciliter leur versionnage.

Le modèle Random Forest V3 enregistré constitue la base des prochaines étapes de gestion des alias, de chargement et de déploiement avec FastAPI.