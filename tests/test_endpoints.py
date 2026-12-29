import pytest

from api.app import app


pytestmark = pytest.mark.integration


# ============================================================
# 1. Test GET /health
# ============================================================

def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok"
    }


# ============================================================
# 2. Test POST /predict avec des donnees valides
# ============================================================

def test_valid_prediction(
    client,
    valid_payload
):

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]

    assert 0 <= result["failure_probability"] <= 1

    assert result["model_version"] == "V3"

    assert result["registry_version"] == "1"

    expected_status = (
        "Panne predite"
        if result["prediction"] == 1
        else "Aucune panne predite"
    )

    assert result["status"] == expected_status


# ============================================================
# 3. Comparaison des quatre predictions de Mohamed
# ============================================================

@pytest.mark.parametrize(
    "index",
    range(4)
)
def test_reference_predictions(
    client,
    reference_examples,
    payload_factory,
    index
):

    example = reference_examples[index]

    payload = payload_factory(
        example["input"]
    )

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == example[
        "expected_prediction"
    ]

    assert result["failure_probability"] == pytest.approx(
        example["expected_failure_probability"],
        rel=1e-9,
        abs=1e-12
    )

    assert result["model_version"] == "V3"

    assert result["registry_version"] == "1"


# ============================================================
# 4. Verification de la couverture des deux classes
# ============================================================

@pytest.mark.parametrize(
    "expected_class",
    [0, 1]
)
def test_prediction_class(
    client,
    reference_examples,
    payload_factory,
    expected_class
):

    matching_examples = [
        example
        for example in reference_examples
        if example["expected_prediction"] == expected_class
    ]

    assert matching_examples, (
        f"Aucun exemple de reference pour la classe "
        f"{expected_class}"
    )

    payload = payload_factory(
        matching_examples[0]["input"]
    )

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    assert response.json()["prediction"] == expected_class


# ============================================================
# 5. Test des valeurs invalides
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("type", "X"),
        ("air_temperature", -298.1),
        ("process_temperature", -308.6),
        ("rotational_speed", -1551),
        ("rotational_speed", "1551"),
        ("torque", -42.8),
        ("tool_wear", -10),
        ("tool_wear", 10.5)
    ]
)
def test_invalid_input(
    client,
    valid_payload,
    field,
    value
):

    valid_payload[field] = value

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", field]
        for error in response.json()["detail"]
    )


# ============================================================
# 6. Test des champs obligatoires manquants
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear"
    ]
)
def test_missing_field(
    client,
    valid_payload,
    field
):

    del valid_payload[field]

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    assert any(
        error["loc"] == ["body", field]
        and error["type"] == "missing"
        for error in response.json()["detail"]
    )


# ============================================================
# 7. Test du champ supplementaire
# ============================================================

def test_extra_field(
    client,
    valid_payload
):

    valid_payload["machine_id"] = "MACHINE-001"

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    assert any(
        error["type"] == "extra_forbidden"
        for error in response.json()["detail"]
    )


# ============================================================
# 8. Test du corps JSON vide
# ============================================================

def test_empty_body(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422

    assert len(response.json()["detail"]) == 6


# ============================================================
# 9. Test d'un JSON mal forme
# ============================================================

def test_malformed_json(client):

    response = client.post(
        "/predict",
        content='{"type":',
        headers={
            "Content-Type": "application/json"
        }
    )

    assert response.status_code == 422


# ============================================================
# 10. Test d'une route inexistante
# ============================================================

def test_unknown_endpoint(client):

    response = client.get("/unknown")

    assert response.status_code == 404


# ============================================================
# 11. Test d'une methode HTTP incorrecte
# ============================================================

def test_invalid_http_method(client):

    response = client.get("/predict")

    assert response.status_code == 405


# ============================================================
# 12. Test de la documentation OpenAPI
# ============================================================

def test_openapi_documentation(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()

    assert "get" in document["paths"]["/health"]

    assert "post" in document["paths"]["/predict"]


# ============================================================
# 13. Test Swagger UI
# ============================================================

def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200

    assert "swagger-ui" in response.text.lower()


# ============================================================
# 14. Test ReDoc
# ============================================================

def test_redoc_documentation(client):

    response = client.get("/redoc")

    assert response.status_code == 200

    assert "redoc" in response.text.lower()


# ============================================================
# 15. Verification que les donnees invalides
#     ne sont pas transmises au modele
# ============================================================

def test_invalid_input_does_not_call_model(
    client,
    valid_payload,
    monkeypatch
):

    service = app.state.model_service

    calls = []

    def fake_predict(data):

        calls.append(data)

        raise AssertionError(
            "Le modele ne doit pas etre appele"
        )

    monkeypatch.setattr(
        service,
        "predict",
        fake_predict
    )

    valid_payload["type"] = "X"

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    assert calls == []


# ============================================================
# 16. Simulation d'un service indisponible
# ============================================================

def test_health_service_unavailable(
    client,
    monkeypatch
):

    monkeypatch.setattr(
        app.state,
        "model_service",
        None
    )

    response = client.get("/health")

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Modele indisponible"
    )


def test_predict_service_unavailable(
    client,
    valid_payload,
    monkeypatch
):

    monkeypatch.setattr(
        app.state,
        "model_service",
        None
    )

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 503


# ============================================================
# 17. Simulation d'une erreur interne
# ============================================================

def test_internal_prediction_error(
    client,
    valid_payload,
    monkeypatch
):

    service = app.state.model_service

    def failing_predict(data):

        raise RuntimeError(
            "Erreur simulee pour le test"
        )

    monkeypatch.setattr(
        service,
        "predict",
        failing_predict
    )

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Erreur interne pendant la prediction"
    )