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

## 9. Gestion des versions du modèle

Afin de démontrer le fonctionnement du versionnage dans MLflow Model Registry, deux modèles issus des expérimentations du TP3 sont enregistrés sous le même nom `predictive-maintenance-model`.

| Version Registry | Version d'entraînement | F1-score | Rôle |
|---|---|---|---|
| 1 | Random Forest V3 | 0.5904 | Champion |
| 2 | Random Forest V2 | 0.3948 | Challenger |

Aucun nouvel entraînement n'a été effectué. Les pipelines existants ont été récupérés depuis MLflow Tracking.

![Versions du modèle](screenshots/tp4/09_model_versions.png)

## 10. Gestion des alias

Les alias permettent de référencer une version du modèle à l'aide d'un nom symbolique, indépendamment de son numéro de version.

### 10.1. Alias champion

L'alias `champion` est attribué au modèle Random Forest V3, car il possède le meilleur F1-score parmi les modèles sélectionnés.

URI du modèle :

`models:/predictive-maintenance-model@champion`

![Alias champion](screenshots/tp4/10_champion_alias.png)

### 10.2. Alias challenger

L'alias `challenger` est attribué au modèle Random Forest V2, qui représente un modèle candidat.

URI du modèle :

`models:/predictive-maintenance-model@challenger`

![Alias challenger](screenshots/tp4/11_challenger_alias.png)

## 11. Déplacement d'un alias et rollback

Le script `registry/deplacer_alias.py` permet de gérer les versions et les alias du modèle.

Une simulation est réalisée avec un alias temporaire `demo` :

1. Attribution de l'alias à la version 1.
2. Déplacement de l'alias vers la version 2.
3. Retour de l'alias vers la version 1.
4. Suppression de l'alias temporaire.

Cette simulation démontre le mécanisme de promotion et de rollback sans modifier l'alias champion officiel.

![Exécution du script](screenshots/tp4/08_alias_execution.png)

## 12. Validation finale des alias

La configuration finale du Model Registry est la suivante :

- Champion : Random Forest V3.
- Challenger : Random Forest V2.
- Statut des deux versions : READY.
- Métrique de sélection : F1-score.

![Vérification des alias](screenshots/tp4/12_alias_verification.png)

L'utilisation des alias facilite le déploiement des modèles et permet de changer la version référencée sans modifier le code de chargement du modèle.


## 13. Chargement du modèle champion

Le script `registry/load_champion.py` permet de charger automatiquement le modèle associé à l'alias `champion` dans MLflow Model Registry.

L'URI utilisée est :

`models:/predictive-maintenance-model@champion`

Cette méthode permet de charger le modèle officiellement sélectionné sans spécifier directement son numéro de version.

![Chargement du champion](screenshots/tp4/13_champion_loading.png)

## 14. Validation du pipeline

Le modèle chargé correspond au pipeline Scikit-learn de Random Forest V3.

Les vérifications réalisées concernent :

- La présence du pipeline complet.
- La présence du prétraitement.
- Le type du classificateur.
- Le nombre d'arbres : 150.
- La profondeur maximale : 10.
- Les six variables d'entrée.
- Les classes de sortie : 0 et 1.

![Validation du pipeline](screenshots/tp4/14_pipeline_validation.png)

## 15. Réalisation des prédictions

Quatre observations du dataset AI4I 2020 sont sélectionnées avec une graine aléatoire fixe :

- Deux observations sans panne.
- Deux observations avec panne.

Le modèle génère les classes prédites ainsi que les probabilités estimées de panne.

Les méthodes `predict()` et `predict_proba()` sont utilisées pour vérifier le fonctionnement du pipeline.

Ce test fonctionnel ne constitue pas une nouvelle évaluation des performances du modèle.

![Prédictions du champion](screenshots/tp4/15_champion_predictions.png)

## 16. Comparaison avec le modèle source

Les prédictions du modèle chargé depuis MLflow Model Registry sont comparées aux prédictions du modèle source enregistré pendant le TP3.

Les classes prédites sont identiques et les probabilités sont égales à la tolérance numérique près.

Cette vérification confirme la cohérence du comportement du modèle après son enregistrement dans le Registry sur les observations sélectionnées.

![Comparaison avec le modèle source](screenshots/tp4/16_source_model_comparison.png)

## 17. Validation finale du champion

Le modèle Random Forest V3 associé à l'alias `champion` a été chargé et validé avec succès.

Les vérifications du pipeline, des prédictions, des probabilités et de la cohérence avec le modèle source ont été réalisées.

![Validation finale](screenshots/tp4/17_champion_final_validation.png)

Le modèle est prêt pour l'étape suivante, qui consiste à exporter le pipeline afin de préparer son intégration dans l'API FastAPI.

## 18. Exportation du modèle champion

Le script `registry/exporter_modele.py` permet de récupérer le modèle associé à l'alias `champion` dans MLflow Model Registry et d'exporter le pipeline Scikit-learn complet au format Joblib.

Cette exportation permet de préparer l'intégration du modèle dans une API FastAPI sans nécessiter une connexion permanente au serveur MLflow.

![Exportation du modèle](screenshots/tp4/18_model_export.png)

## 19. Fichiers générés

Les fichiers suivants sont générés dans le dossier `api/model/` :

| Fichier | Description |
|---|---|
| champion_model.joblib | Pipeline complet de prétraitement et de classification |
| model_metadata.json | Métadonnées, performances et traçabilité |
| prediction_examples.json | Exemples de prédiction pour les tests |
| requirements-model.txt | Versions exactes des dépendances du modèle |

![Fichiers exportés](screenshots/tp4/19_exported_files.png)

## 20. Métadonnées et reproductibilité

Les métadonnées permettent de conserver les informations relatives au modèle exporté, notamment :

- Le nom du modèle enregistré.
- La version du Model Registry.
- L'alias au moment de l'exportation.
- Le Run ID source.
- Les hyperparamètres et les métriques.
- Les variables d'entrée.
- Les versions des bibliothèques.
- La date d'exportation.
- L'empreinte SHA-256.

![Métadonnées](screenshots/tp4/20_model_metadata.png)

## 21. Validation du modèle exporté

Les prédictions et les probabilités du pipeline exporté sont comparées à celles du modèle champion chargé depuis MLflow.

L'intégrité du fichier est également vérifiée grâce à son empreinte SHA-256.

![Validation de l'exportation](screenshots/tp4/21_export_validation.png)

## 22. Validation indépendante de MLflow

Le script `registry/verify_export.py` permet de charger le pipeline Joblib et de vérifier les prédictions sans utiliser MLflow.

Cette validation démontre que le modèle exporté peut être intégré dans une application indépendante du serveur de Tracking et du Model Registry.

![Validation indépendante](screenshots/tp4/22_independent_validation.png)

## 23. Préparation du transfert vers Sarra

Une archive `champion_model_bundle.zip` est préparée afin de transmettre le pipeline et les fichiers nécessaires au développement de l'API FastAPI.

Le code source, les métadonnées, les exemples de prédiction et la documentation sont versionnés sur GitHub.

Le pipeline binaire et les artefacts MLflow ne sont pas directement versionnés dans Git.

![Archive du modèle](screenshots/tp4/23_model_bundle.png)

## 24. Conclusion de la partie Model Registry

La partie Model Registry permet de gérer le cycle de vie du modèle Random Forest sélectionné pendant le TP3.

Les opérations réalisées comprennent :

- L'enregistrement du meilleur modèle.
- La gestion des versions.
- L'attribution des alias champion et challenger.
- Le chargement du modèle par son alias.
- La validation du pipeline.
- L'exportation du modèle.
- La vérification de son intégrité.
- La préparation de son intégration dans FastAPI.

Le modèle champion est prêt à être transféré à Sarra pour la réalisation de la partie API.

Responsable de la partie Model Registry : Mohamed (P2).

