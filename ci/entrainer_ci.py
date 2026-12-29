
# ============================================================
# TP6 - Etape 1 : Entrainement automatique pour la CI/CD
# Projet : Maintenance predictive industrielle
# Responsable : Sarra P1
# ============================================================

# 1. Importation des bibliotheques

import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)


# 2. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"

MODEL_DIR = BASE_DIR / "api" / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

EXAMPLES_PATH = MODEL_DIR / "prediction_examples.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_NAMES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"


def main():

    print("=" * 60)
    print("TP6 - ENTRAINEMENT AUTOMATIQUE CI/CD")
    print("=" * 60)

    # 3. Chargement du dataset

    df = pd.read_csv(DATA_PATH)

    print("\n[OK] Dataset charge")
    print("Dimensions :", df.shape)

    # 4. Selection des variables

    X = df[FEATURE_NAMES].copy()
    y = df[TARGET].copy()

    print("\n[OK] Variables selectionnees")
    print("Nombre de variables :", X.shape[1])

    # 5. Separation Train/Test

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n[OK] Separation Train/Test")
    print("Train :", X_train.shape)
    print("Test  :", X_test.shape)

    # 6. Pretraitement

    categorical_features = ["Type"]

    numerical_features = FEATURE_NAMES[1:]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # 7. Configuration du Random Forest V3

    classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=RANDOM_STATE
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    # 8. Entrainement

    model.fit(X_train, y_train)

    print("\n[OK] Modele Random Forest V3 entraine")

    # 9. Evaluation

    y_pred = model.predict(X_test)

    failure_index = list(model.classes_).index(1)

    y_proba = model.predict_proba(X_test)[:, failure_index]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_proba)
        )
    }

    print("\nResultats du modele :")

    for name, value in metrics.items():
        print(f"{name:12s} : {value:.4f}")

    # 10. Export du pipeline complet

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3
    )

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    print("\n[OK] Modele Joblib exporte")

    # 11. Generation des metadonnees CI

    metadata = {
        "project": "predictive-maintenance",
        "dataset": "AI4I 2020",
        "registered_model_name": (
            "predictive-maintenance-model"
        ),
        "registry_version": "1",
        "training_version": "V3",
        "source_run_id": None,
        "source": "ci-training",
        "algorithm": "RandomForestClassifier",
        "model_type": "sklearn.pipeline.Pipeline",
        "hyperparameters": {
            "n_estimators": 150,
            "max_depth": 10
        },
        "metrics": metrics,
        "number_of_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "feature_dtypes": {
            col: str(X[col].dtype)
            for col in FEATURE_NAMES
        },
        "classes": [
            int(value) for value in model.classes_
        ],
        "class_labels": {
            "0": "Aucune panne predite",
            "1": "Panne predite"
        },
        "export": {
            "format": "joblib",
            "filename": MODEL_PATH.name,
            "file_size_bytes": (
                MODEL_PATH.stat().st_size
            ),
            "sha256": model_hash
        }
    }

    with open(
        METADATA_PATH, "w", encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("[OK] Metadonnees CI generees")

    # 12. Generation des exemples de prediction

    results = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "prediction": y_pred
    })

    examples = []

    for label in [0, 1]:

        positions = results.index[
            (results["actual"] == label)
            & (results["prediction"] == label)
        ][:2]

        if len(positions) < 2:
            raise RuntimeError(
                f"Exemples insuffisants pour la classe {label}"
            )

        for position in positions:

            row = X_test.iloc[position]

            input_data = {
                "Type": str(row["Type"]),
                "Air temperature [K]": float(
                    row["Air temperature [K]"]
                ),
                "Process temperature [K]": float(
                    row["Process temperature [K]"]
                ),
                "Rotational speed [rpm]": int(
                    row["Rotational speed [rpm]"]
                ),
                "Torque [Nm]": float(
                    row["Torque [Nm]"]
                ),
                "Tool wear [min]": int(
                    row["Tool wear [min]"]
                )
            }

            examples.append({
                "input": input_data,
                "actual_class": int(
                    y_test.iloc[position]
                ),
                "expected_prediction": int(
                    y_pred[position]
                ),
                "expected_failure_probability": float(
                    y_proba[position]
                )
            })

    with open(
        EXAMPLES_PATH, "w", encoding="utf-8"
    ) as f:
        json.dump(
            examples,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("[OK] Exemples de prediction generes")

    # 13. Bilan

    print("\n" + "=" * 60)
    print("ENTRAINEMENT CI TERMINE AVEC SUCCES")
    print("=" * 60)

    print("Modele :", MODEL_PATH)
    print("Version d'entrainement : V3")
    print("Nombre de variables :", len(FEATURE_NAMES))
    print("Nombre d'exemples :", len(examples))
    print("Serveur MLflow necessaire : Non")


if __name__ == "__main__":
    main()
