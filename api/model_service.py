
import os
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from api.schemas import PredictionInput, PredictionOutput


# =====================================================
# 1. Configuration
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# =====================================================
# 2. Service de prediction
# =====================================================

class ModelService:

    def __init__(self):

        self.model = None
        self.metadata = None
        self.feature_names = None
        self.failure_class_index = None

        self.model_uri = os.getenv(
            "MODEL_URI",
            str(MODEL_PATH)
        )

        self.tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            "sqlite:///mlflow.db"
        )

        self.model_source = None


    # =================================================
    # 3. Chargement des metadonnees locales
    # =================================================

    def load_metadata(self):

        if not METADATA_PATH.is_file():

            raise FileNotFoundError(
                f"Metadonnees introuvables : {METADATA_PATH}"
            )

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        print("[OK] Metadonnees locales chargees")


    # =================================================
    # 4. Verification de l'integrite du modele local
    # =================================================

    def verify_integrity(self):

        model_path = Path(self.model_uri)

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Modele introuvable : {model_path}"
            )

        expected_hash = self.metadata["export"]["sha256"]

        actual_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:

            raise ValueError(
                "Empreinte SHA-256 incorrecte"
            )

        print("[OK] Integrite SHA-256 validee")


    # =================================================
    # 5. Chargement du modele local
    # =================================================

    def load_local_model(self):

        print("Chargement du modele local...")

        self.load_metadata()

        self.verify_integrity()

        self.model = joblib.load(self.model_uri)

        self.model_source = "local"

        print("[OK] Modele Joblib charge")


    # =================================================
    # 6. Chargement depuis MLflow Model Registry
    # =================================================

    def load_mlflow_model(self):

        print("Chargement du modele depuis MLflow...")

        mlflow.set_tracking_uri(self.tracking_uri)

        mlflow.set_registry_uri(self.tracking_uri)

        client = MlflowClient(
            tracking_uri=self.tracking_uri,
            registry_uri=self.tracking_uri
        )

        model_reference = self.model_uri.removeprefix(
            "models:/"
        )

        # Chargement par alias
        if "@" in model_reference:

            model_name, alias = model_reference.rsplit(
                "@", 1
            )

            model_version = (
                client.get_model_version_by_alias(
                    model_name,
                    alias
                )
            )

        # Chargement par numero de version
        else:

            model_name, version = model_reference.rsplit(
                "/", 1
            )

            model_version = client.get_model_version(
                model_name,
                version
            )

        # Charger la version resolue pour garantir
        # la coherence entre modele et metadonnees
        resolved_uri = (
            f"models:/{model_version.name}/"
            f"{model_version.version}"
        )

        self.model = mlflow.sklearn.load_model(
            resolved_uri
        )

        self.metadata = {
            "registered_model_name": model_version.name,

            "registry_version": str(
                model_version.version
            ),

            "training_version": model_version.tags.get(
                "training_version",
                "unknown"
            ),

            "feature_names": list(
                self.model.feature_names_in_
            ),

            "source_run_id": model_version.run_id
        }

        self.model_source = "mlflow"

        print("[OK] Modele MLflow charge")

        print("URI resolue :", resolved_uri)


    # =================================================
    # 7. Validation du pipeline
    # =================================================

    def validate_model(self):

        if not isinstance(self.model, Pipeline):

            raise TypeError(
                "Le modele charge n'est pas un Pipeline"
            )

        self.feature_names = list(
            self.metadata["feature_names"]
        )

        if self.feature_names != EXPECTED_FEATURES:

            raise ValueError(
                "Variables des metadonnees incorrectes"
            )

        model_features = list(
            self.model.feature_names_in_
        )

        if model_features != self.feature_names:

            raise ValueError(
                "Variables du pipeline incompatibles"
            )

        classes = list(self.model.classes_)

        if set(classes) != {0, 1}:

            raise ValueError(
                "Classes du modele incorrectes"
            )

        self.failure_class_index = classes.index(1)

        print("[OK] Pipeline valide")

        print("[OK] Variables d'entree validees")


    # =================================================
    # 8. Chargement automatique
    # =================================================

    def load_model(self):

        print("=" * 60)

        print("CONFIGURATION DU MODELE")

        print("=" * 60)

        print("MODEL_URI :", self.model_uri)

        if self.model_uri.startswith("models:/"):

            print(
                "MLFLOW_TRACKING_URI :",
                self.tracking_uri
            )

            self.load_mlflow_model()

        else:

            self.load_local_model()

        self.validate_model()

        print("Source du modele :", self.model_source)

        print(
            "Version du modele :",
            self.metadata["training_version"]
        )

        print(
            "Version Registry :",
            self.metadata["registry_version"]
        )

        print("=" * 60)


    # =================================================
    # 9. Verification de la disponibilite
    # =================================================

    def is_ready(self):

        return (
            self.model is not None
            and self.metadata is not None
            and self.feature_names is not None
            and self.failure_class_index is not None
        )


    # =================================================
    # 10. Preparation des donnees
    # =================================================

    def prepare_input(self, data: PredictionInput):

        input_data = {
            "Type": data.type,

            "Air temperature [K]":
                data.air_temperature,

            "Process temperature [K]":
                data.process_temperature,

            "Rotational speed [rpm]":
                data.rotational_speed,

            "Torque [Nm]":
                data.torque,

            "Tool wear [min]":
                data.tool_wear
        }

        dataframe = pd.DataFrame(
            [input_data],
            columns=self.feature_names
        )

        return dataframe


    # =================================================
    # 11. Prediction
    # =================================================

    def predict(self, data: PredictionInput):

        if not self.is_ready():

            raise RuntimeError(
                "Le modele n'est pas disponible"
            )

        dataframe = self.prepare_input(data)

        prediction = int(
            self.model.predict(dataframe)[0]
        )

        probabilities = self.model.predict_proba(
            dataframe
        )[0]

        failure_probability = float(
            probabilities[self.failure_class_index]
        )

        status = (
            "Panne predite"
            if prediction == 1
            else "Aucune panne predite"
        )

        return PredictionOutput(

            prediction=prediction,

            status=status,

            failure_probability=failure_probability,

            model_version=str(
                self.metadata["training_version"]
            ),

            registry_version=str(
                self.metadata["registry_version"]
            )
        )
