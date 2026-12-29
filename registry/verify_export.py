
"""
Verification du modele exporte sans utiliser MLflow.

Responsable : Mohamed (P2)
"""

import hashlib
import json

from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "api" / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

EXAMPLES_PATH = MODEL_DIR / "prediction_examples.json"


def main():

    print("=" * 60)

    print("VERIFICATION INDEPENDANTE DU MODELE EXPORTE")

    print("=" * 60)

    # 1. Chargement des metadonnees

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    # 2. Verification de l'integrite

    actual_checksum = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    expected_checksum = metadata["export"]["sha256"]

    if actual_checksum != expected_checksum:

        raise RuntimeError(
            "Empreinte SHA-256 incorrecte."
        )

    print("Integrite du fichier : VALIDEE")

    # 3. Verification des versions

    for package in [

        "scikit-learn",

        "numpy",

        "pandas",

        "scipy",

        "joblib",

        "threadpoolctl"
    ]:

        expected = metadata["environment"][package]

        installed = version(package)

        if installed != expected:

            raise RuntimeError(

                f"Version incompatible pour {package} : "

                f"{installed}, version attendue : {expected}"
            )

    print("Versions des dependances : VALIDEES")

    # 4. Chargement du pipeline

    model = joblib.load(MODEL_PATH)

    print("Chargement du modele : OK")

    # 5. Chargement des exemples

    with open(
        EXAMPLES_PATH,
        encoding="utf-8"
    ) as file:

        examples = json.load(file)

    feature_names = metadata["feature_names"]

    failure_index = list(model.classes_).index(1)

    # 6. Verification des predictions

    for index, example in enumerate(
        examples,
        start=1
    ):

        X = pd.DataFrame(

            [example["input"]],

            columns=feature_names
        )

        prediction = int(model.predict(X)[0])

        probability = float(

            model.predict_proba(X)[0, failure_index]
        )

        assert prediction == example["expected_prediction"]

        np.testing.assert_allclose(

            probability,

            example["expected_failure_probability"],

            rtol=1e-9,

            atol=1e-12
        )

        print(

            f"Test {index} : OK | "

            f"Classe = {prediction} | "

            f"Probabilite = {probability:.4f}"
        )

    print("\n" + "=" * 60)

    print("TOUS LES TESTS SONT VALIDES")

    print("Le modele fonctionne sans connexion a MLflow.")

    print("=" * 60)


if __name__ == "__main__":

    main()
