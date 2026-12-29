# Réflexion — TP3 : MLflow Tracking

## Question 1 : Quel est le meilleur modèle ? Peut-on le prouver ?

Oui. Grâce à MLflow, nous pouvons comparer les résultats des trois expérimentations Random Forest.

Nous avons choisi le F1-score comme critère principal, car notre dataset présente un déséquilibre important entre les machines en panne et les machines sans panne.

Le modèle V3 est le meilleur selon ce critère, avec un F1-score de 0.5904, contre 0.3948 pour V2 et 0.3017 pour V1.

Nous pouvons justifier ce choix à partir des métriques enregistrées dans MLflow, des graphiques de comparaison et du script de sélection automatique.

## Question 2 : Peut-on redonner exactement le modèle du premier essai ?

Oui. Chaque expérimentation enregistrée dans MLflow possède un identifiant unique appelé Run ID.

Grâce à cet identifiant et à la fonction `mlflow.sklearn.load_model()`, nous pouvons récupérer le pipeline entraîné lors d'une expérimentation précise, sans effectuer un nouvel entraînement.

Dans notre projet, nous avons appliqué cette méthode au meilleur modèle V3 et vérifié que les métriques du modèle rechargé correspondent aux métriques enregistrées.

La même méthode permet de récupérer V1, à condition que ses artefacts soient toujours disponibles.

## Question 3 : Un camarade peut-il reproduire notre travail sur une autre machine ?

Oui, en grande partie.

Git et GitHub permettent de récupérer le code source, le dataset et les configurations des expérimentations.

Le fichier `requirements.txt` permet d'installer les bibliothèques nécessaires, tandis que MLflow conserve les hyperparamètres, les métriques et les informations relatives à l'environnement d'entraînement.

Cependant, les résultats MLflow sont actuellement stockés localement. Un collaborateur doit donc reproduire les expérimentations sur son ordinateur ou accéder à un serveur MLflow partagé.

Des différences entre les systèmes et les versions des bibliothèques peuvent également influencer la reproductibilité.

L'utilisation de Docker dans les prochains TP permettra de standardiser l'environnement d'exécution.

## Conclusion

MLflow complète Git en permettant de suivre non seulement les modifications du code, mais également les expérimentations, les performances et les modèles entraînés.

Cette combinaison améliore la traçabilité, la collaboration et la reproductibilité de notre projet MLOps.

## TP4 — MLflow Model Registry et API REST

### Question 1 : Comment désigner officiellement le modèle à utiliser ?

MLflow Model Registry permet d'enregistrer plusieurs versions d'un modèle et de désigner officiellement celle qui doit être utilisée grâce à un alias.

Dans notre projet, nous avons attribué l'alias champion à la version 1 du modèle predictive-maintenance-model, correspondant au Random Forest V3.

Le modèle peut être identifié avec l'URI suivante :

`models:/predictive-maintenance-model@champion`

Cette approche permet de sélectionner une version officielle sans dépendre directement de son numéro.

### Question 2 : Comment une application peut-elle utiliser le modèle ?

Une application peut utiliser le modèle à travers une API REST développée avec FastAPI.

Elle envoie une requête HTTP POST vers l'endpoint /predict contenant les caractéristiques de la machine au format JSON.

Pydantic vérifie la validité des données avant leur transmission au modèle.

L'API retourne ensuite la classe prédite, la probabilité de panne et les informations de version du modèle.

L'application cliente peut ainsi utiliser le modèle sans connaître son fonctionnement interne.

### Question 3 : Que se passe-t-il quand on change de champion ?

Lorsqu'un nouveau modèle est sélectionné, l'alias champion peut être déplacé vers une autre version dans MLflow Model Registry.

Dans notre projet, puisque l'API utilise une copie locale du modèle exporté, il faut réexporter le nouveau champion, mettre à jour les fichiers du modèle et redémarrer l'API.

Le code de l'API et celui des applications clientes restent inchangés si le nouveau modèle respecte le même contrat d'entrée et de sortie.

Cette approche facilite la mise à jour des modèles et permet de revenir à une version précédente en cas de problème.