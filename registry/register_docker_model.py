
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from mlflow.models import infer_signature


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "api" / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
EXAMPLES_PATH = MODEL_DIR / "prediction_examples.json"

TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENT_NAME = "predictive-maintenance"

MODEL_NAME = "predictive-maintenance-model"

MODEL_ALIAS = "champion"


# ==================================================
# 2. Connexion au serveur MLflow Docker
# ==================================================

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()

print("Connexion MLflow :", TRACKING_URI)


# ==================================================
# 3. Charger le modele et ses metadonnees
# ==================================================

with open(METADATA_PATH, encoding="utf-8") as f:
    metadata = json.load(f)

if metadata["training_version"] != "V3":
    raise ValueError("Le modele exporte doit etre V3.")

# Verification de l'integrite du modele
model_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

if model_hash != metadata["export"]["sha256"]:
    raise ValueError("Le fichier Joblib est invalide.")

model = joblib.load(MODEL_PATH)

print("[OK] Modele V3 charge sans reentrainement")


# ==================================================
# 4. Preparer la signature du modele
# ==================================================

with open(EXAMPLES_PATH, encoding="utf-8") as f:
    examples = json.load(f)

feature_names = metadata["feature_names"]

input_example = pd.DataFrame(
    [examples[0]["input"]],
    columns=feature_names
)

signature = infer_signature(
    input_example,
    model.predict(input_example)
)


# ==================================================
# 5. Eviter les enregistrements en double
# ==================================================

existing_versions = client.search_model_versions(
    f"name = '{MODEL_NAME}'"
)

registered_version = None

for version in existing_versions:

    if (
        version.tags.get("training_version") == "V3"
        and version.tags.get("model_sha256") == model_hash
    ):
        registered_version = version.version

        print(
            "[OK] Modele deja enregistre :",
            registered_version
        )

        break


# ==================================================
# 6. Enregistrer le modele dans MLflow
# ==================================================

if registered_version is None:

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="V3-Docker-Import"
    ) as run:

        # Parametres du modele existant
        mlflow.log_params({
            "model_version": "V3",
            "algorithm": "RandomForestClassifier",
            **metadata["hyperparameters"]
        })

        # Metriques obtenues pendant l'entrainement
        mlflow.log_metrics(metadata["metrics"])

        mlflow.set_tags({
            "training_version": "V3",
            "deployment": "docker-compose",
            "retrained": "false",
            "original_run_id": metadata["source_run_id"]
        })

        # Enregistrer le pipeline deja entraine
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="skops",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
            pip_requirements=str(
                MODEL_DIR / "requirements-model.txt"
            )
        )

        # Enregistrement dans le Model Registry
        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME
        )

        registered_version = registered_model.version

        print(
            "[OK] Nouveau modele enregistre :",
            registered_version
        )


# ==================================================
# 7. Ajouter les tags
# ==================================================

tags = {
    "training_version": "V3",
    "model_sha256": model_hash,
    "algorithm": "RandomForestClassifier",
    "deployment": "docker-compose",
    "original_run_id": metadata["source_run_id"],
    "n_estimators": str(
        metadata["hyperparameters"]["n_estimators"]
    ),
    "max_depth": str(
        metadata["hyperparameters"]["max_depth"]
    ),
    "f1_score": str(metadata["metrics"]["f1_score"]),
    "accuracy": str(metadata["metrics"]["accuracy"]),
    "roc_auc": str(metadata["metrics"]["roc_auc"])
}

for key, value in tags.items():

    client.set_model_version_tag(
        name=MODEL_NAME,
        version=registered_version,
        key=key,
        value=value
    )


# ==================================================
# 8. Attribuer l'alias champion
# ==================================================

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias=MODEL_ALIAS,
    version=registered_version
)


# ==================================================
# 9. Verification finale
# ==================================================

champion = client.get_model_version_by_alias(
    MODEL_NAME,
    MODEL_ALIAS
)

assert champion.tags["training_version"] == "V3"

print("\n" + "=" * 50)
print("ENREGISTREMENT TERMINE AVEC SUCCES")
print("=" * 50)

print("Serveur MLflow :", TRACKING_URI)
print("Modele         :", MODEL_NAME)
print("Version        :", champion.version)
print("Alias          :", MODEL_ALIAS)
print("Entrainement   :", champion.tags["training_version"])
print("F1-score       :", champion.tags["f1_score"])
print("Accuracy       :", champion.tags["accuracy"])
print("ROC-AUC        :", champion.tags["roc_auc"])

print(
    "Model URI      :",
    f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
)

print("=" * 50)

