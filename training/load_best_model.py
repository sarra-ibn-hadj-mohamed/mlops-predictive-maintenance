
# ============================================================
# TP3 - Rechargement et validation du meilleur modele
# Projet : Predictive Maintenance
# ============================================================

# ============================================================
# 1. Importation des bibliotheques
# ============================================================

import hashlib

import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from select_best_run import select_best_run

from train import (
    DATA_PATH,
    load_data,
    evaluate_model
)


# ============================================================
# 2. Recuperation du meilleur run
# ============================================================

def load_best_model():

    best_run, ranked_runs = select_best_run()

    run_id = best_run["run_id"]

    version = best_run["params.model_version"]

    print("=" * 65)
    print("RECUPERATION DU MEILLEUR RUN")
    print("=" * 65)

    print("Version :", version)
    print("Run ID :", run_id)
    print("F1-score :", round(best_run["metrics.f1"], 4))

    # URI du modele sauvegarde dans MLflow
    model_uri = f"runs:/{run_id}/model"

    print("Model URI :", model_uri)

    # Rechargement du pipeline complet
    model = mlflow.sklearn.load_model(model_uri)

    print("\nModele recharge avec succes")
    print("Type :", type(model).__name__)

    return model, best_run


# ============================================================
# 3. Verification du pipeline recharge
# ============================================================

def validate_pipeline(model, best_run):

    print("\n" + "=" * 65)
    print("VALIDATION DU PIPELINE")
    print("=" * 65)

    assert isinstance(model, Pipeline), (
        "Le modele recharge doit etre un Pipeline"
    )

    assert "preprocessor" in model.named_steps

    assert "classifier" in model.named_steps

    classifier = model.named_steps["classifier"]

    assert isinstance(
        classifier,
        RandomForestClassifier
    )

    assert model.n_features_in_ == 6

    assert classifier.n_estimators == int(
        best_run["params.n_estimators"]
    )

    assert classifier.max_depth == int(
        best_run["params.max_depth"]
    )

    print("Pretraitement : disponible")
    print("Classificateur :", type(classifier).__name__)
    print("Nombre de variables :", model.n_features_in_)
    print("Nombre d'arbres :", classifier.n_estimators)
    print("Profondeur maximale :", classifier.max_depth)

    print("\nVariables attendues :")

    for feature in model.feature_names_in_:
        print("-", feature)

    print("\nVALIDATION DU PIPELINE REUSSIE")


# ============================================================
# 4. Verification du dataset
# ============================================================

def validate_dataset(best_run):

    current_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    logged_hash = best_run.get(
        "tags.dataset_sha256"
    )

    if pd.isna(logged_hash):
        raise ValueError(
            "Empreinte du dataset absente dans MLflow"
        )

    assert current_hash == logged_hash, (
        "Le dataset actuel est different "
        "du dataset utilise pendant l'entrainement"
    )

    print("\nDataset identique au dataset d'entrainement")


# ============================================================
# 5. Evaluation du modele recharge
# ============================================================

def validate_metrics(model, best_run):

    print("\n" + "=" * 65)
    print("EVALUATION DU MODELE RECHARGE")
    print("=" * 65)

    X_train, X_test, y_train, y_test = load_data()

    # Aucun entrainement : uniquement des predictions
    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    comparison = []

    for name, value in metrics.items():

        logged_value = float(
            best_run[f"metrics.{name}"]
        )

        identical = np.isclose(
            value,
            logged_value,
            rtol=0,
            atol=1e-8
        )

        comparison.append({
            "Metric": name,
            "MLflow": logged_value,
            "Reloaded model": value,
            "Difference": abs(value - logged_value),
            "Status": "OK" if identical else "ERROR"
        })

    comparison_df = pd.DataFrame(comparison)

    print(
        comparison_df.round(8).to_string(index=False)
    )

    assert comparison_df["Status"].eq("OK").all(), (
        "Les metriques ne correspondent pas "
        "aux valeurs enregistrees dans MLflow"
    )

    print("\nNombre d'observations de test :", len(X_test))

    print("VALIDATION DES METRIQUES REUSSIE")

    return X_test, y_test


# ============================================================
# 6. Prediction sur une nouvelle observation
# ============================================================

def predict_new_machine(model):

    print("\n" + "=" * 65)
    print("PREDICTION SUR UNE NOUVELLE MACHINE")
    print("=" * 65)

    machine = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1450,
        "Torque [Nm]": 42.5,
        "Tool wear [min]": 120
    }])

    # Respecter l'ordre des variables du pipeline
    machine = machine[
        list(model.feature_names_in_)
    ]

    print("\nCaracteristiques de la machine :")

    print(machine.to_string(index=False))

    # Prediction de la classe
    prediction = int(
        model.predict(machine)[0]
    )

    # Probabilites estimees par le modele
    probabilities = model.predict_proba(machine)[0]

    classes = list(model.classes_)

    probability_normal = float(
        probabilities[classes.index(0)]
    )

    probability_failure = float(
        probabilities[classes.index(1)]
    )

    result = (
        "PANNE DETECTEE"
        if prediction == 1
        else "AUCUNE PANNE PREDITE"
    )

    print("\nClasse predite :", prediction)

    print("Resultat :", result)

    print(
        f"Probabilite sans panne : "
        f"{probability_normal:.2%}"
    )

    print(
        f"Probabilite de panne : "
        f"{probability_failure:.2%}"
    )

    assert prediction in [0, 1]

    assert np.isclose(
        probability_normal + probability_failure,
        1.0
    )

    print("\nVALIDATION DE LA PREDICTION REUSSIE")


# ============================================================
# 7. Point d'entree du script
# ============================================================

if __name__ == "__main__":

    model, best_run = load_best_model()

    validate_pipeline(model, best_run)

    validate_dataset(best_run)

    validate_metrics(model, best_run)

    predict_new_machine(model)

    print("\n" + "=" * 65)
    print("VALIDATION COMPLETE DU MODELE RECHARGE")
    print("=" * 65)
