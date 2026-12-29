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