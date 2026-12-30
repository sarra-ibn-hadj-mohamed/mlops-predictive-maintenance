# TP7 — Questions de compréhension

**Projet :** Maintenance prédictive industrielle

**Binôme :** Sarra P1 et Mohamed P2

## Question 1

**Quelle différence y a-t-il entre un Pod et un Deployment ? Pourquoi ne crée-t-on presque jamais de Pod seul ?**

Un Pod est une unité d'exécution qui contient un ou plusieurs conteneurs. Un Deployment permet de gérer plusieurs Pods, de maintenir le nombre de réplicas souhaité et de gérer les mises à jour.

Un Pod créé seul n'est pas automatiquement recréé après sa suppression. Dans notre projet, le Deployment recrée automatiquement les Pods supprimés.

## Question 2

**Quelle différence y a-t-il entre la sonde readiness et la sonde liveness ? Que se passe-t-il quand chacune échoue ?**

La sonde readiness vérifie si le Pod est prêt à recevoir des requêtes. Si elle échoue, le Pod ne reçoit plus de trafic du Service.

La sonde liveness vérifie si le conteneur fonctionne correctement. Si elle échoue plusieurs fois, Kubernetes redémarre le conteneur.

Dans notre projet, les deux sondes utilisent l'endpoint `/health`.

## Question 3

**Pourquoi faut-il un Service alors que chaque Pod a déjà une adresse IP ?**

L'adresse IP d'un Pod peut changer lorsqu'il est recréé. Le Service fournit une adresse stable et permet de répartir les requêtes entre les différents Pods disponibles.

## Question 4

**Comment le Service sait-il quels Pods choisir ? Que se passe-t-il si le selector ne correspond à aucun label ?**

Le Service sélectionne les Pods grâce à son selector. Dans notre projet, le label utilisé est `app: predictive-maintenance`.

Si aucun Pod ne possède le label correspondant, le Service ne dispose d'aucun endpoint utilisable et les requêtes ne peuvent pas atteindre l'API.

## Question 5

**Vous modifiez la valeur de MODEL_URI dans le ConfigMap et vous appliquez le fichier. Les Pods utilisent-ils la nouvelle valeur ? Pourquoi, et que faut-il faire ?**

Non, les Pods existants conservent l'ancienne valeur, car les variables d'environnement sont chargées au démarrage du conteneur.

Il faut recréer les Pods avec la commande :

```bash
kubectl rollout restart deployment/maintenance-api
```

Les nouveaux Pods utilisent alors la valeur actualisée du ConfigMap.

## Question 6

**Que garantit maxUnavailable: 0 pendant une mise à jour ? Expliquez ce qui s'est passé avec l'image churn-api:9.9.**

Cette configuration empêche le Deployment de réduire volontairement le nombre de réplicas disponibles pendant une mise à jour.

Dans notre projet, nous avons utilisé l'image inexistante `mlops-predictive-maintenance:9.9`. Le nouveau Pod n'a pas pu démarrer, mais les deux anciens Pods sont restés opérationnels. L'API est donc restée accessible pendant cet échec.

## Question 7

**Après un rollout undo, quel fichier faut-il vérifier, et pourquoi ?**

Il faut vérifier le fichier `k8s/deployment.yaml`.

La commande `rollout undo` restaure la configuration du Deployment dans le cluster, mais ne modifie pas le fichier YAML local. Si ce fichier contient encore une configuration incorrecte, une nouvelle application du manifeste peut reproduire l'erreur.

Dans notre projet, le fichier conserve l'image correcte 2.0.

## Question 8

**Vous lancez kubectl scale --replicas=4, puis un collègue exécute kubectl apply -f k8s/. Combien de Pods restent-ils, et pourquoi ?**

Il reste deux Pods, car le fichier `deployment.yaml` contient `replicas: 2`.

La commande `kubectl scale` modifie temporairement le nombre de réplicas dans le cluster. L'application du manifeste restaure ensuite l'état déclaré dans le fichier YAML.

## Question 9

**Citez trois choses que Kubernetes apporte par rapport à Docker Compose pour notre API de churn.**

Dans notre projet de maintenance prédictive, Kubernetes apporte notamment :

- L'auto-réparation grâce à la recréation automatique des Pods supprimés.
- La gestion des mises à jour progressives avec Rolling Update et Rollback.
- La réplication de l'API avec répartition de charge et adaptation du nombre de Pods.

## Question 10

**Quelle est la différence entre requests et limits ? Que se passe-t-il quand un conteneur dépasse sa limite de mémoire ?**

Les requests représentent les ressources demandées par un conteneur et permettent à Kubernetes de déterminer où placer le Pod.

Les limits représentent les ressources maximales autorisées.

Si un conteneur dépasse sa limite de mémoire, il peut être arrêté avec le statut OOMKilled, puis redémarré.

Dans notre projet, chaque conteneur demande 100m de CPU et 256Mi de mémoire, avec des limites de 500m de CPU et 1Gi de mémoire.