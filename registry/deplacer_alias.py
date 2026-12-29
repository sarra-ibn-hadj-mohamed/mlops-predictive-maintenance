
"""
TP4 - Etape 4 : Gestion des versions et des alias
dans MLflow Model Registry.

Projet : Maintenance predictive industrielle
Responsable : Mohamed (P2)
"""

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient


# ==================================================
# 1. Configuration
# ==================================================

TRACKING_URI = "sqlite:///mlflow.db"

EXPERIMENT_NAME = "predictive-maintenance"

REGISTERED_MODEL_NAME = "predictive-maintenance-model"


# ==================================================
# 2. Recherche d'un run par version d'entrainement
# ==================================================

def get_run_by_training_version(training_version):

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise ValueError(
            f"Experience introuvable : {EXPERIMENT_NAME}"
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' AND "
            f"params.model_version = '{training_version}'"
        ),
        order_by=["metrics.f1 DESC"]
    )

    if runs.empty:
        raise ValueError(
            f"Aucun run disponible pour {training_version}"
        )

    if "metrics.f1" not in runs.columns:
        raise ValueError("Metrique F1 introuvable.")

    runs = runs.dropna(subset=["metrics.f1"])

    if runs.empty:
        raise ValueError("Aucun F1-score valide.")

    return runs.iloc[0]


# ==================================================
# 3. Recherche ou enregistrement d'une version
# ==================================================

def get_or_register_version(client, run):

    run_id = run["run_id"]

    training_version = str(
        run["params.model_version"]
    )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    # Eviter les enregistrements en double

    for version in versions:

        if (
            version.run_id == run_id
            and version.status == "READY"
        ):

            print(
                f"Random Forest {training_version} "
                f"deja enregistre : version {version.version}"
            )

            return version

    # Verification du modele existant

    model_uri = f"runs:/{run_id}/model"

    mlflow.sklearn.load_model(model_uri)

    # Enregistrement du modele

    registered_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
        await_registration_for=300
    )

    version_number = registered_version.version

    if registered_version.status != "READY":
        raise RuntimeError(
            "La nouvelle version n'est pas disponible."
        )

    # Description de la version

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version_number,
        description=(
            f"Random Forest {training_version}. "
            f"F1-score : {run['metrics.f1']:.4f}. "
            "Modele candidat pour la maintenance predictive."
        )
    )

    # Ajout des metadonnees

    tags = {
        "project": "predictive-maintenance",
        "dataset": "AI4I 2020",
        "algorithm": "RandomForestClassifier",
        "training_version": training_version,
        "selection_metric": "f1",
        "f1_score": f"{run['metrics.f1']:.4f}",
        "accuracy": f"{run['metrics.accuracy']:.4f}",
        "roc_auc": f"{run['metrics.roc_auc']:.4f}",
        "n_estimators": str(run["params.n_estimators"]),
        "max_depth": str(run["params.max_depth"]),
        "source_run_id": run_id,
        "responsible": "Mohamed P2"
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version_number,
            key=key,
            value=value
        )

    print(
        f"Random Forest {training_version} "
        f"enregistre : version {version_number}"
    )

    return client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version_number
    )


# ==================================================
# 4. Attribution d'un alias
# ==================================================

def assign_alias(client, alias, version):

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=alias,
        version=version
    )

    model_info = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias=alias
    )

    if str(model_info.version) != str(version):
        raise RuntimeError(
            f"Attribution incorrecte de l'alias {alias}"
        )

    print(
        f"Alias @{alias} -> Registry Version "
        f"{model_info.version}"
    )

    return model_info


# ==================================================
# 5. Gestion des alias champion et challenger
# ==================================================

def manage_model_aliases():

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)

    client = MlflowClient()

    print("=" * 60)
    print("TP4 - GESTION DES VERSIONS ET DES ALIAS")
    print("=" * 60)

    # Recuperation des runs du TP3

    run_v3 = get_run_by_training_version("V3")
    run_v2 = get_run_by_training_version("V2")

    f1_v3 = float(run_v3["metrics.f1"])
    f1_v2 = float(run_v2["metrics.f1"])

    print("\nComparaison des modeles")
    print("-" * 60)

    print(f"Random Forest V3 : F1 = {f1_v3:.4f}")
    print(f"Random Forest V2 : F1 = {f1_v2:.4f}")

    if f1_v3 <= f1_v2:
        raise ValueError(
            "V3 ne possede pas le meilleur F1-score "
            "par rapport a V2."
        )

    # Recuperation ou enregistrement des versions

    print("\nVersions du Model Registry")
    print("-" * 60)

    champion_version = get_or_register_version(
        client, run_v3
    )

    challenger_version = get_or_register_version(
        client, run_v2
    )

    # Attribution des alias officiels

    print("\nAttribution des alias")
    print("-" * 60)

    assign_alias(
        client,
        "champion",
        champion_version.version
    )

    assign_alias(
        client,
        "challenger",
        challenger_version.version
    )

    # ==================================================
    # 6. Simulation du deplacement d'un alias
    # ==================================================

    print("\nSimulation du deplacement d'un alias")
    print("-" * 60)

    # Utilisation d'un alias de demonstration
    # pour ne pas modifier le champion officiel.

    try:

        print("Situation initiale :")

        assign_alias(
            client,
            "demo",
            champion_version.version
        )

        print("\nDeplacement vers le modele candidat :")

        assign_alias(
            client,
            "demo",
            challenger_version.version
        )

        print("\nRetour vers le meilleur modele :")

        assign_alias(
            client,
            "demo",
            champion_version.version
        )

    finally:

        # Suppression de l'alias temporaire

        client.delete_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="demo"
        )

    print("\nAlias temporaire @demo supprime.")

    # ==================================================
    # 7. Verification finale
    # ==================================================

    champion = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion"
    )

    challenger = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias="challenger"
    )

    assert champion.run_id == run_v3["run_id"]
    assert challenger.run_id == run_v2["run_id"]
    assert champion.status == "READY"
    assert challenger.status == "READY"

    print("\n" + "=" * 60)
    print("CONFIGURATION FINALE DU MODEL REGISTRY")
    print("=" * 60)

    print("\nCHAMPION")
    print(f"Version Registry : {champion.version}")
    print("Version ML       : V3")
    print(f"F1-score         : {f1_v3:.4f}")
    print(f"Statut           : {champion.status}")

    print("\nCHALLENGER")
    print(f"Version Registry : {challenger.version}")
    print("Version ML       : V2")
    print(f"F1-score         : {f1_v2:.4f}")
    print(f"Statut           : {challenger.status}")

    print("\nURI du champion :")
    print(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )

    print("\nURI du challenger :")
    print(
        f"models:/{REGISTERED_MODEL_NAME}@challenger"
    )

    print("\nGestion des alias terminee avec succes.")
    print("=" * 60)


# ==================================================
# 8. Execution principale
# ==================================================

if __name__ == "__main__":

    manage_model_aliases()
