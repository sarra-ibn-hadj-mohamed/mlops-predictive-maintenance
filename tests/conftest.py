import json
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from api.app import app
from api.model_service import ModelService


# ============================================================
# 1. Chemins du projet
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "api" / "model"

EXAMPLES_PATH = MODEL_DIR / "prediction_examples.json"

METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ============================================================
# 2. Chargement des exemples de reference
# ============================================================

@pytest.fixture(scope="session")
def reference_examples():

    with EXAMPLES_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        examples = json.load(file)

    assert len(examples) == 4

    return examples


# ============================================================
# 3. Chargement des metadonnees
# ============================================================

@pytest.fixture(scope="session")
def model_metadata():

    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 4. Conversion des variables vers le format API
# ============================================================

def to_api_payload(original_input):

    return {
        "type": original_input["Type"],

        "air_temperature":
            original_input["Air temperature [K]"],

        "process_temperature":
            original_input["Process temperature [K]"],

        "rotational_speed":
            original_input["Rotational speed [rpm]"],

        "torque":
            original_input["Torque [Nm]"],

        "tool_wear":
            original_input["Tool wear [min]"]
    }


@pytest.fixture
def payload_factory():

    return to_api_payload


# ============================================================
# 5. Exemple valide
# ============================================================

@pytest.fixture
def valid_payload():

    return {
        "type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551,
        "torque": 42.8,
        "tool_wear": 0
    }


# ============================================================
# 6. Service Machine Learning
# ============================================================

@pytest.fixture(scope="session")
def model_service():

    service = ModelService()

    service.load_model()

    assert service.is_ready()

    return service


# ============================================================
# 7. Client de test FastAPI
# ============================================================

@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client