# TP2 — Traçabilité et reproductibilité des expérimentations

## 1. Objectif

L'objectif de cette partie est d'assurer la traçabilité des expérimentations Machine Learning grâce à Git et GitHub, et de permettre la récupération et la reproduction des anciennes versions du modèle.

## 2. Traçabilité des expérimentations

Chaque expérimentation Random Forest est associée à un commit Git permettant d'identifier précisément la version du code utilisée.

| Version | Algorithme | n_estimators | max_depth | Commit Git | Responsable |
|---|---|---:|---:|---|---|
| V1 | Random Forest | 50 | 3 | 8f845bb2 | Sarra |
| V2 | Random Forest | 100 | 5 | 6247cbc8 | Mohamed |
| V3 | Random Forest | 150 | 10 | 61e52b28 | Mohamed |

## 3. Consultation de l'historique Git

Les commandes suivantes ont été utilisées pour analyser l'historique du projet :

```bash
git log --oneline --graph --all --decorate
git log --oneline -- notebooks/predictive_maintenance_model.ipynb
git shortlog -sn --all
```

## 4. Comparaison des expérimentations

Les différences entre les versions ont été consultées avec les commandes suivantes :

```bash
git diff --stat 8f845bb2 6247cbc8
git diff --stat 6247cbc8 61e52b28
git diff --stat 8f845bb2 61e52b28
```

Git permet ainsi de suivre l'évolution du code et des configurations des modèles.

## 5. Collaboration et versionnement

Le projet utilise plusieurs branches Git pour organiser le travail du binôme.

Chaque membre réalise ses tâches sur une branche dédiée avant l'intégration dans la branche develop.

L'historique Git permet d'identifier les auteurs, les dates et les modifications associées à chaque contribution.

## 6. Conclusion

Git et GitHub assurent la traçabilité du code source et des configurations des expérimentations.

Cependant, le versionnement du code ne suffit pas à garantir la reproductibilité complète d'un modèle Machine Learning. Il est également nécessaire de contrôler les données, les dépendances, les paramètres et l'environnement d'exécution.

Les prochaines étapes permettront de vérifier la récupération et la reproductibilité d'une ancienne expérimentation.