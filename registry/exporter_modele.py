
"""
TP4 - Etape 6 : Exportation du modele champion.

Projet : Maintenance predictive industrielle
Responsable : Mohamed (P2)
"""

import hashlib
import json
import platform

from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

import joblib
import mlflow
import numpy as np

from load_champion import (
    load_champion,
    validate_pipeline,
    prepare_samples
)


# ==================================================
# 1. Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

EXPORT_DIR = ROOT_DIR / "api" / "model"

MODEL_PATH = EXPORT_DIR / "champion_model.joblib"

METADATA_PATH = EXPORT_DIR / "model_metadata.json"

EXAMPLES_PATH = EXPORT_DIR / "prediction_examples.json"

REQUIREMENTS_PATH = EXPORT_DIR / "requirements-model.txt"


# ==================================================
# 2. Calcul de l'empreinte SHA-256
# ==================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# ==================================================
# 3. Exportation du pipeline
# ==================================================

def export_pipeline(model):

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3
    )

    file_size = MODEL_PATH.stat().st_size

    checksum = calculate_sha256(MODEL_PATH)

    print("\nExportation du pipeline")
    print("-" * 60)

    print("Fichier :", MODEL_PATH.name)

    print(
        f"Taille : {file_size / (1024 * 1024):.2f} Mo"
    )

    print("SHA-256 :", checksum)

    return file_size, checksum


# ==================================================
# 4. Exportation des metadonnees
# ==================================================

def export_metadata(
    model,
    model_info,
    feature_names,
    X_samples,
    file_size,
    checksum
):

    classifier = model.steps[-1][1]

    metadata = {

        "project": "predictive-maintenance",

        "dataset": "AI4I 2020",

        "registered_model_name": model_info.name,

        "registry_version": str(model_info.version),

        "training_version": model_info.tags.get(
            "training_version"
        ),

        "alias_at_export": "champion",

        "source_run_id": model_info.run_id,

        "source_model_uri": (
            f"models:/{model_info.name}/{model_info.version}"
        ),

        "algorithm": "RandomForestClassifier",

        "model_type": "sklearn.pipeline.Pipeline",

        "hyperparameters": {

            "n_estimators": classifier.n_estimators,

            "max_depth": classifier.max_depth
        },

        "metrics": {

            "f1_score": float(
                model_info.tags["f1_score"]
            ),

            "accuracy": float(
                model_info.tags["accuracy"]
            ),

            "roc_auc": float(
                model_info.tags["roc_auc"]
            )
        },

        "number_of_features": len(feature_names),

        "feature_names": feature_names,

        "feature_dtypes": {
            name: str(X_samples[name].dtype)
            for name in feature_names
        },

        "classes": [
            int(value)
            for value in model.classes_
        ],

        "class_labels": {

            "0": "Aucune panne predite",

            "1": "Panne predite"
        },

        "environment": {

            "python": platform.python_version(),

            "scikit-learn": version("scikit-learn"),

            "numpy": version("numpy"),

            "pandas": version("pandas"),

            "scipy": version("scipy"),

            "joblib": version("joblib"),

            "threadpoolctl": version("threadpoolctl"),

            "mlflow": mlflow.__version__
        },

        "export": {

            "format": "joblib",

            "filename": MODEL_PATH.name,

            "file_size_bytes": file_size,

            "sha256": checksum,

            "exported_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "responsible": "Mohamed P2"
        }
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nMetadonnees exportees :", METADATA_PATH.name)

    return metadata


# ==================================================
# 5. Exportation des versions des dependances
# ==================================================

def export_requirements():

    packages = [

        "scikit-learn",

        "numpy",

        "pandas",

        "scipy",

        "joblib",

        "threadpoolctl"
    ]

    requirements = [

        f"{package}=={version(package)}"

        for package in packages
    ]

    REQUIREMENTS_PATH.write_text(

        "\n".join(requirements) + "\n",

        encoding="utf-8"
    )

    print("\nDependances du modele :")

    for requirement in requirements:

        print(" -", requirement)


# ==================================================
# 6. Exportation des exemples de prediction
# ==================================================

def export_prediction_examples(
    model,
    X_samples,
    y_true
):

    predictions = model.predict(X_samples)

    probabilities = model.predict_proba(X_samples)

    failure_index = list(model.classes_).index(1)

    input_records = json.loads(
        X_samples.to_json(
            orient="records",
            double_precision=15
        )
    )

    examples = []

    for index, input_data in enumerate(input_records):

        example = {

            "input": input_data,

            "actual_class": int(y_true[index]),

            "expected_prediction": int(
                predictions[index]
            ),

            "expected_failure_probability": float(
                probabilities[index, failure_index]
            )
        }

        examples.append(example)

    with open(
        EXAMPLES_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            examples,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nExemples de prediction exportes.")

    print("Nombre d'exemples :", len(examples))

    return predictions, probabilities


# ==================================================
# 7. Validation du modele exporte
# ==================================================

def validate_exported_model(
    X_samples,
    original_predictions,
    original_probabilities,
    expected_checksum
):

    print("\nValidation du modele exporte")
    print("-" * 60)

    actual_checksum = calculate_sha256(
        MODEL_PATH
    )

    if actual_checksum != expected_checksum:

        raise RuntimeError(
            "Erreur d'integrite du fichier exporte."
        )

    exported_model = joblib.load(MODEL_PATH)

    exported_predictions = exported_model.predict(
        X_samples
    )

    exported_probabilities = (
        exported_model.predict_proba(X_samples)
    )

    np.testing.assert_array_equal(

        original_predictions,

        exported_predictions
    )

    np.testing.assert_allclose(

        original_probabilities,

        exported_probabilities,

        rtol=1e-9,

        atol=1e-12
    )

    print("Integrite SHA-256       : VALIDEE")

    print("Chargement Joblib       : VALIDE")

    print("Predictions identiques  : OUI")

    print("Probabilites identiques : OUI")

    print("Pipeline exporte        : VALIDE")


# ==================================================
# 8. Execution principale
# ==================================================

def main():

    print("=" * 60)

    print("TP4 - EXPORTATION DU MODELE CHAMPION")

    print("=" * 60)

    # Chargement depuis MLflow Model Registry

    model, model_info = load_champion()

    # Verification du pipeline

    feature_names = validate_pipeline(model)

    # Preparation des donnees de demonstration

    X_samples, y_true = prepare_samples(
        feature_names
    )

    # Exportation du pipeline

    file_size, checksum = export_pipeline(model)

    # Exportation des metadonnees

    export_metadata(

        model,

        model_info,

        feature_names,

        X_samples,

        file_size,

        checksum
    )

    # Exportation des dependances

    export_requirements()

    # Exportation des exemples

    predictions, probabilities = (
        export_prediction_examples(
            model,
            X_samples,
            y_true
        )
    )

    # Validation du modele exporte

    validate_exported_model(

        X_samples,

        predictions,

        probabilities,

        checksum
    )

    print("\n" + "=" * 60)

    print("EXPORTATION TERMINEE AVEC SUCCES")

    print("=" * 60)

    print("Modele : Random Forest V3")

    print("Alias source : champion")

    print("Format : Joblib")

    print("Dossier : api/model/")

    print("\nFichiers generes :")

    for path in [

        MODEL_PATH,

        METADATA_PATH,

        EXAMPLES_PATH,

        REQUIREMENTS_PATH
    ]:

        print(" -", path.name)

    print("\nModele pret pour le transfert vers Sarra.")

    print("=" * 60)


if __name__ == "__main__":

    main()
