### Problèmes rencontrés et solutions appliquées

#### Incompatibilité des versions Python

Lors de l'installation des dépendances, une incompatibilité a été détectée entre les environnements Python des deux membres du binôme.

Mohamed utilisait Python 3.13.14, tandis que l'environnement initial de Sarra utilisait Python 3.11.9.

La bibliothèque SciPy 1.18.1 nécessitant Python 3.12 ou supérieur, l'installation des dépendances du modèle ne pouvait pas être finalisée.

La solution retenue consiste à harmoniser les environnements en utilisant Python 3.13, sans modifier les versions des bibliothèques associées au modèle champion.

#### Erreur d'importation de Pydantic Core

Une erreur d'importation de `ArgsKwargs` dans Pydantic Core a été rencontrée lors de la vérification de FastAPI.

Une réinstallation de Pydantic et de sa dépendance Pydantic Core a permis de résoudre ce premier problème.

#### Erreur d'importation de Scikit-learn

Une seconde erreur a été détectée lors de l'importation de Scikit-learn.

L'analyse du dossier des bibliothèques a révélé la présence de fichiers binaires compilés pour Python 3.11, identifiables par le suffixe `cp311`.

La solution retenue a été de préparer un environnement virtuel propre et de réinstaller les dépendances définies dans les fichiers de configuration du projet.

#### Validation finale des dépendances

La commande suivante a été exécutée :

```cmd
python -m pip check
```

Résultat obtenu :

```text
No broken requirements found.
```

L'importation de toutes les bibliothèques nécessaires au projet a également été réalisée avec succès.

```text
Toutes les dependances sont disponibles
```

Cette correction permet de conserver les versions des dépendances du modèle champion sans modifier le pipeline entraîné ni effectuer un nouvel entraînement.

Elle illustre l'importance de la reproductibilité des environnements et de la gestion des dépendances dans une démarche MLOps.

![Validation des dépendances](screenshots/tp4/28_dependencies_validation.png)

## 14. Développement de l'API REST avec FastAPI

### 14.1. Objectif

Cette étape consiste à rendre le modèle champion Random Forest V3 accessible à travers une API REST.

L'API permet de recevoir les caractéristiques d'une machine industrielle, de valider les données d'entrée et de retourner une prédiction de panne accompagnée de sa probabilité.

### 14.2. Architecture de l'API

L'API est organisée en trois modules principaux :

| Fichier | Responsabilité |
|---|---|
| api/schemas.py | Validation des données avec Pydantic |
| api/model_service.py | Chargement du pipeline et génération des prédictions |
| api/app.py | Initialisation de FastAPI et définition des endpoints |

Cette séparation facilite la maintenance, la réutilisation du code et les tests automatisés.

### 14.3. Validation des données avec Pydantic

Le schéma PredictionInput définit les six variables nécessaires au modèle :

- Type de produit.
- Température de l'air.
- Température du processus.
- Vitesse de rotation.
- Couple mécanique.
- Usure de l'outil.

Les contraintes de validation permettent de refuser les types de produits inconnus, les valeurs négatives non autorisées, les champs manquants et les champs supplémentaires.

Le schéma PredictionOutput définit la structure de la réponse retournée par l'API.

### 14.4. Chargement du modèle champion

Le service ModelService charge le pipeline exporté par Mohamed depuis le fichier champion_model.joblib.

Avant son chargement, l'empreinte SHA-256 est comparée à celle enregistrée dans model_metadata.json.

Les variables d'entrée et les classes du modèle sont également vérifiées.

![Validation du service](screenshots/tp4/32_model_service_validation.png)

### 14.5. Cycle de vie de l'application

Le mécanisme lifespan de FastAPI permet de charger le modèle une seule fois au démarrage du serveur.

Le modèle reste disponible pendant toute la durée d'exécution du processus.

Cette approche évite le rechargement du pipeline à chaque requête et permet de réutiliser le même modèle pour toutes les prédictions.

### 14.6. Endpoint GET /health

Cet endpoint permet de vérifier la disponibilité du service de prédiction.

La réponse attendue est :

```json
{
    "status": "ok"
}
```

Le code HTTP retourné est 200 lorsque le modèle est disponible.

![Health endpoint](screenshots/tp4/34_health_endpoint.png)

### 14.7. Endpoint POST /predict

Cet endpoint reçoit les six variables d'entrée au format JSON.

Les données sont validées par Pydantic puis converties en DataFrame Pandas, en respectant les noms et l'ordre des variables utilisés pendant l'entraînement.

Le pipeline génère ensuite la classe prédite et la probabilité estimée de panne.

La réponse contient :

- prediction : classe prédite, 0 ou 1.
- status : interprétation de la prédiction.
- failure_probability : probabilité estimée de panne.
- model_version : version du modèle entraîné.
- registry_version : version dans MLflow Model Registry.

![Prediction endpoint](screenshots/tp4/35_predict_endpoint.png)

### 14.8. Gestion des erreurs

L'API utilise les codes HTTP suivants :

| Code | Signification |
|---|---|
| 200 | Requête réussie |
| 422 | Données d'entrée invalides |
| 503 | Service de prédiction indisponible |
| 500 | Erreur interne pendant la prédiction |

Les erreurs de validation sont automatiquement gérées par FastAPI et Pydantic.

![Erreur de validation](screenshots/tp4/36_pydantic_validation_error.png)

### 14.9. Lancement du serveur

Le serveur Uvicorn est démarré depuis la racine du projet avec la commande suivante :

```cmd
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

L'API est accessible à l'adresse http://127.0.0.1:8000.

![Demarrage de FastAPI](screenshots/tp4/33_fastapi_startup.png)

### 14.10. Validation de la reproductibilité

Les quatre exemples de prédiction exportés par Mohamed ont été réutilisés pour vérifier le fonctionnement du nouveau service.

Les classes prédites et les probabilités obtenues sont comparées aux résultats de référence.

Cette validation permet de confirmer que l'intégration du pipeline dans le service de prédiction conserve son comportement.

![Validation des predictions](screenshots/tp4/37_api_service_predictions.png)

### 14.11. Conclusion

L'API REST a été développée avec FastAPI et Pydantic.

Elle permet d'exploiter le modèle champion exporté depuis MLflow Model Registry sans nouvel entraînement.

Les endpoints /health et /predict ont été implémentés et soumis à des tests préliminaires.

La prochaine étape consiste à réaliser les tests détaillés avec Swagger UI.

Responsable : Sarra (P1).