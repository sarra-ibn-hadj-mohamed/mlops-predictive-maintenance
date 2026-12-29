
# ============================================================
# TP3 - MLflow Tracking
# Projet : Predictive Maintenance
# ============================================================

# ============================================================
# 1. Importation des bibliotheques
# ============================================================

import argparse
import time
import sys
import hashlib
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import sklearn

from mlflow.models import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# ============================================================
# 2. Configuration generale du projet
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"

TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

EXPERIMENT_NAME = "predictive-maintenance"

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ============================================================
# 3. Configuration des trois experimentations
# ============================================================

EXPERIMENTS = {
    "V1": {
        "n_estimators": 50,
        "max_depth": 3,
        "random_state": RANDOM_STATE,
        "class_weight": "balanced",
        "n_jobs": -1
    },

    "V2": {
        "n_estimators": 100,
        "max_depth": 5,
        "random_state": RANDOM_STATE,
        "class_weight": "balanced",
        "n_jobs": -1
    },

    "V3": {
        "n_estimators": 150,
        "max_depth": 10,
        "random_state": RANDOM_STATE,
        "class_weight": "balanced",
        "n_jobs": -1
    }
}


# ============================================================
# 4. Chargement et preparation des donnees
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    X = df[features]
    y = df["Machine failure"]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


# ============================================================
# 5. Creation du pipeline Random Forest
# ============================================================

def build_pipeline(params):

    categorical_features = ["Type"]

    numerical_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "num",
                "passthrough",
                numerical_features
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(**params)
            )
        ]
    )

    return pipeline


# ============================================================
# 6. Evaluation du modele
# ============================================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(
            y_test, y_pred
        ),

        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),

        "f1": f1_score(
            y_test, y_pred, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test, y_proba
        )
    }

    return metrics


# ============================================================
# 7. Enregistrement des graphiques dans MLflow
# ============================================================

def log_artifacts(model, X_test, y_test):

    # Matrice de confusion
    disp = ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        cmap="Blues"
    )

    disp.ax_.set_title("Confusion Matrix")

    mlflow.log_figure(
        disp.figure_,
        "plots/confusion_matrix.png"
    )

    plt.close(disp.figure_)

    # Courbe ROC
    roc = RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    roc.ax_.set_title("ROC Curve")

    mlflow.log_figure(
        roc.figure_,
        "plots/roc_curve.png"
    )

    plt.close(roc.figure_)


# ============================================================
# 8. Entrainement et integration de MLflow
# ============================================================

def train_model(version):

    # Configuration de MLflow
    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    # Chargement des donnees
    X_train, X_test, y_train, y_test = load_data()

    # Configuration du modele
    params = EXPERIMENTS[version]

    model = build_pipeline(params)

    # Creation d'un run MLflow
    with mlflow.start_run(
        run_name=f"RandomForest-{version}"
    ) as run:

        # 8.1. Enregistrement des parametres

        mlflow.log_params(params)

        mlflow.log_param("model_version", version)
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_samples", len(X_test))

        # 8.2. Informations de reproductibilite

        mlflow.set_tags({
            "algorithm": "RandomForestClassifier",
            "dataset": "AI4I 2020",
            "project": "predictive-maintenance",
            "python_version": sys.version.split()[0],
            "sklearn_version": sklearn.__version__,
            "mlflow_version": mlflow.__version__,
            "dataset_sha256": hashlib.sha256(
                DATA_PATH.read_bytes()
            ).hexdigest()
        })

        # 8.3. Entrainement du modele

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        # 8.4. Evaluation du modele

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics["training_time"] = training_time

        # 8.5. Enregistrement des metriques

        mlflow.log_metrics(metrics)

        # 8.6. Signature du modele

        signature = infer_signature(
            X_train,
            model.predict(X_train)
        )

        # 8.7. Enregistrement du pipeline

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
            serialization_format="cloudpickle"
        )

        # 8.8. Enregistrement des graphiques

        log_artifacts(
            model,
            X_test,
            y_test
        )

        # 8.9. Affichage des resultats

        print("=" * 55)
        print(f"EXPERIMENTATION RANDOM FOREST {version}")
        print("=" * 55)

        print("Run ID :", run.info.run_id)

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("=" * 55)
        print("Experimentation enregistree dans MLflow")

        return run.info.run_id


# ============================================================
# 9. Point d'entree du script
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MLflow Predictive Maintenance Training"
    )

    parser.add_argument(
        "--version",
        choices=["V1", "V2", "V3", "all"],
        default="V1",
        help="Version du modele a entrainer"
    )

    args = parser.parse_args()

    if args.version == "all":

        for version in EXPERIMENTS:
            train_model(version)

    else:

        train_model(args.version)
