import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline

from api.schemas import PredictionInput, PredictionOutput


# ============================================================
# 1. Definition des chemins
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ============================================================
# 2. Variables attendues par le pipeline
# ============================================================

EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# ============================================================
# 3. Service de prediction
# ============================================================

class ModelService:

    def __init__(self):

        self.model = None
        self.metadata = None
        self.feature_names = None
        self.failure_class_index = None


    # --------------------------------------------------------
    # Chargement des metadonnees
    # --------------------------------------------------------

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

        print("[OK] Metadonnees chargees")


    # --------------------------------------------------------
    # Verification de l'integrite du modele
    # --------------------------------------------------------

    def verify_integrity(self):

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Modele introuvable : {MODEL_PATH}"
            )

        expected_hash = self.metadata["export"]["sha256"]

        actual_hash = hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:

            raise ValueError(
                "Empreinte SHA-256 incorrecte"
            )

        print("[OK] Integrite SHA-256 validee")


    # --------------------------------------------------------
    # Chargement du pipeline champion
    # --------------------------------------------------------

    def load_model(self):

        self.load_metadata()

        self.verify_integrity()

        self.model = joblib.load(MODEL_PATH)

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

        print("[OK] Pipeline champion charge")
        print("[OK] Variables d'entree validees")

        print(
            "Version du modele :",
            self.metadata["training_version"]
        )

        print(
            "Version Registry :",
            self.metadata["registry_version"]
        )


    # --------------------------------------------------------
    # Verification de la disponibilite du modele
    # --------------------------------------------------------

    def is_ready(self):

        return (
            self.model is not None
            and self.metadata is not None
            and self.feature_names is not None
            and self.failure_class_index is not None
        )


    # --------------------------------------------------------
    # Transformation des donnees d'entree
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Generation de la prediction
    # --------------------------------------------------------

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