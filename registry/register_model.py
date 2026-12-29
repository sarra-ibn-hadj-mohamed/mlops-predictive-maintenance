"""
TP4 - Etape 2 : Enregistrement du meilleur modele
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
# 2. Recherche du meilleur run
# ==================================================

def get_best_run():

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise ValueError(
            f"Experience introuvable : {EXPERIMENT_NAME}"
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.f1 DESC"]
    )

    if runs.empty:
        raise ValueError("Aucun run termine disponible.")

    if "metrics.f1" not in runs.columns:
        raise ValueError("Metrique F1 introuvable.")

    runs = runs.dropna(subset=["metrics.f1"])

    if runs.empty:
        raise ValueError("Aucun run avec un F1-score valide.")

    return runs.iloc[0]


# ==================================================
# 3. Enregistrement du meilleur modele
# ==================================================

def register_best_model():

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)

    client = MlflowClient()

    print("=" * 60)
    print("TP4 - MLFLOW MODEL REGISTRY")
    print("=" * 60)

    best_run = get_best_run()

    run_id = best_run["run_id"]

    model_version = best_run["params.model_version"]

    f1_score = float(best_run["metrics.f1"])

    accuracy = float(best_run["metrics.accuracy"])

    roc_auc = float(best_run["metrics.roc_auc"])

    n_estimators = int(
        float(best_run["params.n_estimators"])
    )

    max_depth = int(
        float(best_run["params.max_depth"])
    )

    print("\nMeilleur run selectionne")
    print("-" * 60)

    print(f"Run ID          : {run_id}")
    print(f"Modele          : Random Forest {model_version}")
    print(f"F1-score        : {f1_score:.4f}")
    print(f"Accuracy        : {accuracy:.4f}")
    print(f"ROC-AUC         : {roc_auc:.4f}")
    print(f"Nombre arbres   : {n_estimators}")
    print(f"Profondeur max  : {max_depth}")

    # Verification du modele attendu

    if (
        model_version != "V3"
        or n_estimators != 150
        or max_depth != 10
    ):
        raise ValueError(
            "Le meilleur modele ne correspond pas "
            "a la configuration V3 attendue."
        )

    # URI du modele enregistre pendant le TP3

    model_uri = "models:/predictive-maintenance-model/1"

    print(f"\nModel URI : {model_uri}")

    # Verification de la disponibilite du modele

    pipeline = mlflow.sklearn.load_model(model_uri)

    print(
        "Pipeline charge avec succes :",
        type(pipeline).__name__
    )

    # Recherche des versions deja enregistrees

    existing_versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    registered_version = None

    for version in existing_versions:

        if (
            version.run_id == run_id
            and version.status == "READY"
        ):
            registered_version = version

            print(
                "\nCe run est deja enregistre "
                "dans le Model Registry."
            )

            break

    # Enregistrement si le modele n'existe pas

    if registered_version is None:

        print("\nEnregistrement du modele...")

        registered_version = mlflow.register_model(
            model_uri=model_uri,
            name=REGISTERED_MODEL_NAME,
            await_registration_for=300
        )

    registry_version = registered_version.version

    # ==================================================
    # 4. Description du modele
    # ==================================================

    client.update_registered_model(
        name=REGISTERED_MODEL_NAME,
        description=(
            "Modele de maintenance predictive industrielle "
            "base sur le dataset AI4I 2020. "
            "Classification binaire des pannes industrielles."
        )
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=registry_version,
        description=(
            f"Random Forest {model_version}. "
            f"F1-score : {f1_score:.4f}. "
            f"Accuracy : {accuracy:.4f}. "
            f"ROC-AUC : {roc_auc:.4f}. "
            f"Run source : {run_id}."
        )
    )

    # ==================================================
    # 5. Ajout des tags
    # ==================================================

    tags = {
        "project": "predictive-maintenance",
        "dataset": "AI4I 2020",
        "algorithm": "RandomForestClassifier",
        "training_version": str(model_version),
        "selection_metric": "f1",
        "f1_score": f"{f1_score:.4f}",
        "accuracy": f"{accuracy:.4f}",
        "roc_auc": f"{roc_auc:.4f}",
        "n_estimators": str(n_estimators),
        "max_depth": str(max_depth),
        "source_run_id": run_id,
        "responsible": "Mohamed P2"
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=registry_version,
            key=key,
            value=value
        )

    # ==================================================
    # 6. Verification finale
    # ==================================================

    model_info = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=registry_version
    )

    if model_info.status != "READY":
        raise RuntimeError(
            f"Modele non disponible : {model_info.status}"
        )

    if model_info.run_id != run_id:
        raise RuntimeError(
            "Le Run ID du modele enregistre est incorrect."
        )

    print("\n" + "=" * 60)
    print("ENREGISTREMENT TERMINE AVEC SUCCES")
    print("=" * 60)

    print(f"Nom du modele    : {model_info.name}")
    print(f"Version Registry : {model_info.version}")
    print(f"Version ML       : {model_version}")
    print(f"Statut           : {model_info.status}")
    print(f"Run ID source    : {model_info.run_id}")

    print(
        f"Registry URI     : "
        f"models:/{REGISTERED_MODEL_NAME}/{registry_version}"
    )

    print("=" * 60)


# ==================================================
# 7. Execution principale
# ==================================================

if __name__ == "__main__":

    register_best_model()