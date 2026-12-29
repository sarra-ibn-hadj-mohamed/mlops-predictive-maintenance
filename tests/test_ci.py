
# ============================================================
# TP6 - Etape 2 : Tests automatiques CI/CD
# Projet : Maintenance predictive industrielle
# Responsable : Sarra P1
# ============================================================

# 1. Importation des bibliotheques

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app


# 2. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "api" / "model"

MODEL_PATH = MODEL_DIR / "champion_model.joblib"

EXAMPLES_PATH = MODEL_DIR / "prediction_examples.json"


# 3. Preparation du client FastAPI

@pytest.fixture(scope="module")
def client():

    # Forcer le chargement du modele Joblib local
    with pytest.MonkeyPatch.context() as mp:

        mp.setenv("MODEL_URI", str(MODEL_PATH))

        # Executer le cycle de vie de FastAPI
        with TestClient(app) as test_client:
            yield test_client


# 4. Chargement des exemples de prediction

@pytest.fixture(scope="module")
def examples():

    with open(
        EXAMPLES_PATH, "r", encoding="utf-8"
    ) as f:

        return json.load(f)


# 5. Conversion des variables vers le format API

def to_api_payload(example):

    data = example["input"]

    return {
        "type": str(data["Type"]),

        "air_temperature": float(
            data["Air temperature [K]"]
        ),

        "process_temperature": float(
            data["Process temperature [K]"]
        ),

        "rotational_speed": int(
            data["Rotational speed [rpm]"]
        ),

        "torque": float(
            data["Torque [Nm]"]
        ),

        "tool_wear": int(
            data["Tool wear [min]"]
        )
    }


# 6. Test 1 : Disponibilite de l'API

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {"status": "ok"}


# 7. Test 2 : Machine normale

def test_machine_normale(client, examples):

    example = next(
        item for item in examples
        if item["expected_prediction"] == 0
    )

    payload = to_api_payload(example)

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 0

    assert result["model_version"] == "V3"

    assert result["failure_probability"] == pytest.approx(
        example["expected_failure_probability"],
        rel=1e-9,
        abs=1e-12
    )


# 8. Test 3 : Machine en panne

def test_machine_en_panne(client, examples):

    example = next(
        item for item in examples
        if item["expected_prediction"] == 1
    )

    payload = to_api_payload(example)

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1

    assert result["model_version"] == "V3"

    assert result["failure_probability"] == pytest.approx(
        example["expected_failure_probability"],
        rel=1e-9,
        abs=1e-12
    )


# 9. Test 4 : Donnee invalide

def test_donnee_invalide(client, examples):

    payload = to_api_payload(examples[0])

    # Introduire une valeur invalide
    payload["type"] = "X"

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422
