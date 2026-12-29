
# ============================================================
# TP3 - Selection du meilleur Run MLflow
# Projet : Predictive Maintenance
# ============================================================

from pathlib import Path

import mlflow


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

EXPERIMENT_NAME = "predictive-maintenance"

SELECTION_METRIC = "f1"


# ============================================================
# 2. Recuperation des runs valides
# ============================================================

def get_valid_runs():

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise ValueError(
            f"Experience introuvable : {EXPERIMENT_NAME}"
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'"
    )

    if runs.empty:
        raise ValueError("Aucun run valide disponible")

    required_columns = [
        "params.model_version",
        "metrics.accuracy",
        "metrics.precision",
        "metrics.recall",
        "metrics.f1",
        "metrics.roc_auc",
        "metrics.training_time"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in runs.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    runs = runs.dropna(subset=required_columns)

    runs = runs[
        runs["params.model_version"].isin(
            ["V1", "V2", "V3"]
        )
    ]

    # Conserver le dernier run valide de chaque version
    runs = runs.sort_values(
        by="start_time",
        ascending=False
    )

    runs = runs.drop_duplicates(
        subset="params.model_version",
        keep="first"
    )

    expected_versions = {"V1", "V2", "V3"}

    available_versions = set(
        runs["params.model_version"]
    )

    if not expected_versions.issubset(available_versions):
        raise ValueError(
            "Les trois versions V1, V2 et V3 "
            "doivent etre disponibles."
        )

    return runs


# ============================================================
# 3. Classement des experimentations
# ============================================================

def rank_runs(runs):

    ranked_runs = runs.sort_values(
        by=[
            f"metrics.{SELECTION_METRIC}",
            "metrics.recall",
            "metrics.roc_auc"
        ],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return ranked_runs


# ============================================================
# 4. Selection du meilleur Run
# ============================================================

def select_best_run():

    runs = get_valid_runs()

    ranked_runs = rank_runs(runs)

    best_run = ranked_runs.iloc[0]

    return best_run, ranked_runs


# ============================================================
# 5. Affichage des resultats
# ============================================================

def display_results(best_run, ranked_runs):

    columns = [
        "params.model_version",
        "metrics.accuracy",
        "metrics.precision",
        "metrics.recall",
        "metrics.f1",
        "metrics.roc_auc",
        "metrics.training_time"
    ]

    results = ranked_runs[columns].copy()

    results.columns = [
        "Version",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Training time"
    ]

    print("=" * 75)
    print("CLASSEMENT DES EXPERIMENTATIONS MLFLOW")
    print("=" * 75)

    print(
        results.round(4).to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("MEILLEUR RUN SELECTIONNE")
    print("=" * 75)

    print("Version :", best_run["params.model_version"])
    print("Run ID :", best_run["run_id"])
    print("Critere de selection :", SELECTION_METRIC)

    print(
        "Accuracy :",
        round(best_run["metrics.accuracy"], 4)
    )

    print(
        "Precision :",
        round(best_run["metrics.precision"], 4)
    )

    print(
        "Recall :",
        round(best_run["metrics.recall"], 4)
    )

    print(
        "F1-score :",
        round(best_run["metrics.f1"], 4)
    )

    print(
        "ROC-AUC :",
        round(best_run["metrics.roc_auc"], 4)
    )

    print("=" * 75)


# ============================================================
# 6. Point d'entree
# ============================================================

if __name__ == "__main__":

    best_run, ranked_runs = select_best_run()

    display_results(best_run, ranked_runs)
