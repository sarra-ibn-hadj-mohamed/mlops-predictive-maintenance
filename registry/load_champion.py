
"""
TP4 - Etape 5 : Chargement et validation du champion.

Projet : Maintenance predictive industrielle
Responsable : Mohamed (P2)
"""

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# ==================================================
# 1. Configuration
# ==================================================

TRACKING_URI = "sqlite:///mlflow.db"

REGISTERED_MODEL_NAME = "predictive-maintenance-model"

MODEL_ALIAS = "champion"

MODEL_URI = (
    f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
)

DATA_PATH = Path("data/ai4i2020.csv")

TARGET = "Machine failure"


# ==================================================
# 2. Chargement du modele champion
# ==================================================

def load_champion():

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)

    client = MlflowClient()

    model_info = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS
    )

    print("\nInformations du modele champion")
    print("-" * 60)

    print(f"Nom             : {model_info.name}")
    print(f"Version Registry: {model_info.version}")
    print(f"Alias           : {MODEL_ALIAS}")
    print(f"Version ML      : {model_info.tags.get('training_version')}")
    print(f"F1-score        : {model_info.tags.get('f1_score')}")
    print(f"Statut          : {model_info.status}")
    print(f"Run ID          : {model_info.run_id}")
    print(f"Model URI       : {MODEL_URI}")

    if model_info.status != "READY":
        raise RuntimeError("Le champion n'est pas disponible.")

    if model_info.tags.get("training_version") != "V3":
        raise ValueError("Le champion ne correspond pas a V3.")

    model = mlflow.sklearn.load_model(MODEL_URI)

    print("\nModele champion charge avec succes.")

    return model, model_info


# ==================================================
# 3. Verification du pipeline
# ==================================================

def validate_pipeline(model):

    print("\nVerification du pipeline")
    print("-" * 60)

    if not isinstance(model, Pipeline):
        raise TypeError(
            "Le modele charge n'est pas un pipeline Scikit-learn."
        )

    print("Type du modele :", type(model).__name__)

    print("\nEtapes du pipeline :")

    for name, step in model.steps:
        print(f" - {name} : {type(step).__name__}")

    classifier = model.steps[-1][1]

    if not isinstance(classifier, RandomForestClassifier):
        raise TypeError(
            "Le classificateur final n'est pas Random Forest."
        )

    print("\nParametres du classificateur :")

    print("n_estimators :", classifier.n_estimators)
    print("max_depth    :", classifier.max_depth)
    print("Classes      :", classifier.classes_)

    assert classifier.n_estimators == 150
    assert classifier.max_depth == 10

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Les noms des variables du pipeline sont indisponibles."
        )

    feature_names = list(model.feature_names_in_)

    print("\nVariables attendues :")

    for index, feature in enumerate(feature_names, start=1):
        print(f"{index}. {feature}")

    assert len(feature_names) == 6

    print("\nPipeline valide avec succes.")

    return feature_names


# ==================================================
# 4. Preparation des donnees de demonstration
# ==================================================

def prepare_samples(feature_names):

    print("\nPreparation des donnees de demonstration")
    print("-" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    required_columns = feature_names + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    # Deux observations sans panne

    normal_samples = df[df[TARGET] == 0].sample(
        n=2,
        random_state=42
    )

    # Deux observations avec panne

    failure_samples = df[df[TARGET] == 1].sample(
        n=2,
        random_state=42
    )

    samples = pd.concat(
        [normal_samples, failure_samples],
        ignore_index=True
    )

    X_samples = samples[feature_names].copy()

    y_true = samples[TARGET].to_numpy()

    print("Nombre d'observations :", len(X_samples))

    print("\nDonnees d'entree :")
    print(X_samples.to_string(index=False))

    return X_samples, y_true


# ==================================================
# 5. Realisation des predictions
# ==================================================

def make_predictions(model, X_samples, y_true):

    print("\nPredictions du modele champion")
    print("-" * 60)

    predictions = model.predict(X_samples)

    probabilities = model.predict_proba(X_samples)

    # Identification de la colonne de la classe 1

    classes = list(model.classes_)

    failure_index = classes.index(1)

    failure_probabilities = probabilities[:, failure_index]

    results = pd.DataFrame({
        "Classe_reelle": y_true,
        "Classe_predite": predictions,
        "Probabilite_panne": failure_probabilities
    })

    results["Statut_predit"] = results["Classe_predite"].map({
        0: "Aucune panne predite",
        1: "Panne predite"
    })

    results["Prediction_correcte"] = (
        results["Classe_reelle"]
        == results["Classe_predite"]
    )

    print(results.round(4).to_string(index=False))

    assert len(predictions) == len(X_samples)

    assert set(predictions).issubset({0, 1})

    assert np.all(np.isfinite(probabilities))

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0
    )

    print("\nFormat des predictions valide.")

    return predictions, probabilities


# ==================================================
# 6. Comparaison avec le modele source du TP3
# ==================================================

def compare_with_source(
    model_info,
    X_samples,
    champion_predictions,
    champion_probabilities
):

    print("\nComparaison avec le modele source du TP3")
    print("-" * 60)

    source_uri = f"runs:/{model_info.run_id}/model"

    source_model = mlflow.sklearn.load_model(
        source_uri
    )

    source_predictions = source_model.predict(
        X_samples
    )

    source_probabilities = source_model.predict_proba(
        X_samples
    )

    np.testing.assert_array_equal(
        champion_predictions,
        source_predictions
    )

    np.testing.assert_allclose(
        champion_probabilities,
        source_probabilities,
        rtol=1e-9,
        atol=1e-12
    )

    print("Predictions identiques : OUI")
    print("Probabilites identiques : OUI")
    print("Coherence avec le modele source : VALIDEE")


# ==================================================
# 7. Execution principale
# ==================================================

def main():

    print("=" * 60)
    print("TP4 - CHARGEMENT ET VALIDATION DU CHAMPION")
    print("=" * 60)

    model, model_info = load_champion()

    feature_names = validate_pipeline(model)

    X_samples, y_true = prepare_samples(feature_names)

    predictions, probabilities = make_predictions(
        model,
        X_samples,
        y_true
    )

    compare_with_source(
        model_info,
        X_samples,
        predictions,
        probabilities
    )

    print("\n" + "=" * 60)
    print("VALIDATION DU CHAMPION TERMINEE AVEC SUCCES")
    print("=" * 60)

    print("Modele charge         : Random Forest V3")
    print("Pipeline             : VALIDE")
    print("Predictions          : VALIDEES")
    print("Probabilites         : VALIDEES")
    print("Coherence avec TP3   : VALIDEE")
    print("Exportation          : PRET")

    print("=" * 60)


if __name__ == "__main__":
    main()
