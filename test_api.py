import json
import math
import sys

from pathlib import Path

import requests


# ============================================================
# 1. Configuration
# ============================================================

BASE_URL = "http://127.0.0.1:8000"

TIMEOUT = 10

ROOT_DIR = Path(__file__).resolve().parent

EXAMPLES_PATH = (
    ROOT_DIR
    / "api"
    / "model"
    / "prediction_examples.json"
)


# ============================================================
# 2. Chargement des exemples de reference
# ============================================================

def load_examples():

    with EXAMPLES_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 3. Conversion des variables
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


# ============================================================
# 4. Verification de la disponibilite de l'API
# ============================================================

def check_health():

    response = requests.get(
        f"{BASE_URL}/health",
        timeout=TIMEOUT
    )

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok"
    }

    print("HTTP :", response.status_code)

    print("Reponse :", response.json())


# ============================================================
# 5. Test d'une prediction de reference
# ============================================================

def check_prediction(example):

    payload = to_api_payload(
        example["input"]
    )

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=TIMEOUT
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == example[
        "expected_prediction"
    ]

    assert math.isclose(
        result["failure_probability"],
        example["expected_failure_probability"],
        rel_tol=1e-9,
        abs_tol=1e-12
    )

    assert result["model_version"] == "V3"

    assert result["registry_version"] == "1"

    print("HTTP :", response.status_code)

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )


# ============================================================
# 6. Test des donnees invalides
# ============================================================

def check_invalid_input():

    payload = {
        "type": "X",
        "air_temperature": -298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551,
        "torque": 42.8,
        "tool_wear": 0
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=TIMEOUT
    )

    assert response.status_code == 422

    errors = response.json()["detail"]

    invalid_fields = {
        error["loc"][-1]
        for error in errors
    }

    assert "type" in invalid_fields

    assert "air_temperature" in invalid_fields

    print("HTTP :", response.status_code)

    print(
        json.dumps(
            response.json(),
            indent=4,
            ensure_ascii=False
        )
    )


# ============================================================
# 7. Test d'un champ manquant
# ============================================================

def check_missing_field():

    payload = {
        "type": "M",
        "air_temperature": 298.1,
        "process_temperature": 308.6,
        "rotational_speed": 1551,
        "tool_wear": 0
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=TIMEOUT
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", "torque"]
        and error["type"] == "missing"
        for error in response.json()["detail"]
    )

    print("HTTP :", response.status_code)


# ============================================================
# 8. Execution et rapport des tests
# ============================================================

def main():

    print("=" * 65)

    print("TESTS HTTP - API DE MAINTENANCE PREDICTIVE")

    print("=" * 65)

    try:

        examples = load_examples()

        assert len(examples) == 4

    except Exception as error:

        print("Erreur de preparation :", error)

        return 1

    tests = [
        ("GET /health", check_health)
    ]

    for index, example in enumerate(
        examples,
        start=1
    ):

        tests.append(
            (
                f"POST /predict - Reference {index}",
                lambda example=example:
                    check_prediction(example)
            )
        )

    tests.extend(
        [
            (
                "POST /predict - Donnees invalides",
                check_invalid_input
            ),
            (
                "POST /predict - Champ manquant",
                check_missing_field
            )
        ]
    )

    passed = 0

    failed = 0

    for name, test_function in tests:

        print("\n" + "-" * 65)

        print(name)

        print("-" * 65)

        try:

            test_function()

            passed += 1

            print("[OK] TEST VALIDE")

        except Exception as error:

            failed += 1

            print(
                "[ECHEC]",
                type(error).__name__,
                str(error)
            )

    print("\n" + "=" * 65)

    print("RAPPORT FINAL DES TESTS HTTP")

    print("=" * 65)

    print("Nombre total :", len(tests))

    print("Tests reussis :", passed)

    print("Tests echoues :", failed)

    print(
        "Taux de reussite :",
        f"{passed / len(tests) * 100:.2f}%"
    )

    print("=" * 65)

    return 0 if failed == 0 else 1


# ============================================================
# 9. Point d'entree
# ============================================================

if __name__ == "__main__":

    sys.exit(main())