
# TP6 — Questions de réflexion

## Projet : Maintenance prédictive industrielle

Responsable : Mohamed P2

### Question 1

Quelle est la différence entre l'intégration continue (CI)
et la livraison continue (CD) ?

**Réponse :**

L'intégration continue (CI) consiste à vérifier automatiquement
les modifications du code en exécutant les tests à chaque push.

La livraison continue (CD) consiste à préparer automatiquement
une version validée de l'application pour sa livraison.

Dans notre projet, la CI entraîne et teste le modèle.
La CD construit et publie l'image Docker sur GHCR.

### Question 2

Pourquoi le pipeline entraîne-t-il le modèle au lieu
de le récupérer dans Git ?

**Réponse :**

Le modèle est entraîné automatiquement pour garantir
la reproductibilité et utiliser les données et le code
de la version actuelle du projet.

Cela évite également de stocker des fichiers binaires
volumineux dans Git.

Dans notre projet, le script ci/entrainer_ci.py génère
automatiquement le modèle Random Forest V3.

### Question 3

À quoi sert needs: tests dans le workflow GitHub Actions ?

**Réponse :**

L'instruction needs: tests indique que le job de construction
de l'image Docker dépend du job de tests.

La construction et la publication ne sont exécutées
que si les tests réussissent.

Cela évite de publier une application contenant des erreurs.

### Question 4

Pourquoi la publication de l'image n'a-t-elle lieu
que sur la branche develop ?

**Réponse :**

La branche develop contient le travail intégré des membres
du binôme.

Limiter la publication à cette branche permet d'éviter
de publier des versions intermédiaires ou non intégrées
provenant des branches individuelles.

Les autres branches servent au développement et aux tests.

### Question 5

Pourquoi GitHub ne peut-il pas appeler directement
http://localhost:8080, et que fait ngrok ?

**Réponse :**

L'adresse localhost désigne uniquement la machine locale.
GitHub ne peut donc pas accéder directement au serveur
Jenkins installé sur notre ordinateur.

Ngrok crée un tunnel HTTPS public qui transmet les requêtes
de GitHub vers Jenkins.

Dans notre projet, Jenkins utilise le port externe 8081.

### Question 6

Qu'est-ce qu'un webhook, et en quoi est-il préférable
à une vérification de GitHub toutes les cinq minutes ?

**Réponse :**

Un webhook est une notification HTTP envoyée automatiquement
lorsqu'un événement se produit.

Dans notre projet, GitHub envoie une requête POST à Jenkins
après un push.

Cela permet de déclencher immédiatement le pipeline,
sans effectuer des vérifications périodiques inutiles.

### Question 7

Pourquoi le jeton GitHub est-il enregistré dans Credentials
et non écrit dans le Jenkinsfile ?

**Réponse :**

Le jeton GitHub est une information confidentielle.

L'écrire dans le Jenkinsfile risquerait de l'exposer
dans le dépôt Git et son historique.

Jenkins Credentials permet de stocker le jeton séparément
et de l'utiliser pendant l'exécution du pipeline.

### Question 8

Pourquoi monte-t-on le socket Docker dans le conteneur
Jenkins, et quel risque cela comporte-t-il ?

**Réponse :**

Le montage du socket Docker permet à Jenkins de communiquer
avec le moteur Docker de la machine hôte.

Jenkins peut ainsi construire, exécuter et publier
des images Docker.

Cependant, cet accès donne des privilèges importants
sur la machine hôte et présente un risque de sécurité.

Il doit être limité aux pipelines et utilisateurs de confiance.

### Question 9

Citez deux différences entre GitHub Actions et Jenkins.

**Réponse :**

1. GitHub Actions est directement intégré à GitHub et peut
   utiliser des runners hébergés par GitHub, tandis que Jenkins
   est un serveur CI/CD que nous installons et administrons.

2. GitHub Actions utilise des workflows YAML, tandis que
   Jenkins utilise principalement un Jenkinsfile écrit
   avec la syntaxe Pipeline basée sur Groovy.

Dans notre projet, les deux solutions permettent
d'automatiser les mêmes opérations CI/CD.
