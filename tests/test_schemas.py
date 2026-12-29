import pytest

from pydantic import ValidationError

from api.schemas import (
    PredictionInput,
    PredictionOutput,
    HealthResponse
)


pytestmark = pytest.mark.unit


# ============================================================
# 1. Validation des donnees correctes
# ============================================================

def test_valid_input(valid_payload):

    data = PredictionInput(**valid_payload)

    assert data.type == "M"

    assert data.air_temperature == 298.1

    assert data.rotational_speed == 1551

    assert data.tool_wear == 0


# ============================================================
# 2. Validation des trois types de produit
# ============================================================

@pytest.mark.parametrize(
    "product_type",
    ["L", "M", "H"]
)
def test_valid_product_types(
    valid_payload,
    product_type
):

    valid_payload["type"] = product_type

    data = PredictionInput(**valid_payload)

    assert data.type == product_type


# ============================================================
# 3. Validation des valeurs incorrectes
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("type", "X"),
        ("air_temperature", -298.1),
        ("air_temperature", 0),
        ("process_temperature", -308.6),
        ("process_temperature", 0),
        ("rotational_speed", -1551),
        ("rotational_speed", 0),
        ("rotational_speed", "1551"),
        ("torque", -42.8),
        ("tool_wear", -10),
        ("tool_wear", 10.5),
        ("air_temperature", float("inf")),
        ("torque", float("nan"))
    ]
)
def test_invalid_values(
    valid_payload,
    field,
    value
):

    valid_payload[field] = value

    with pytest.raises(ValidationError) as error:

        PredictionInput(**valid_payload)

    assert any(
        item["loc"] == (field,)
        for item in error.value.errors()
    )


# ============================================================
# 4. Validation des champs obligatoires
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
def test_missing_required_field(
    valid_payload,
    field
):

    del valid_payload[field]

    with pytest.raises(ValidationError) as error:

        PredictionInput(**valid_payload)

    assert any(
        item["loc"] == (field,)
        and item["type"] == "missing"
        for item in error.value.errors()
    )


# ============================================================
# 5. Validation des champs supplementaires
# ============================================================

def test_extra_field(valid_payload):

    valid_payload["machine_id"] = "MACHINE-001"

    with pytest.raises(ValidationError) as error:

        PredictionInput(**valid_payload)

    assert any(
        item["type"] == "extra_forbidden"
        for item in error.value.errors()
    )


# ============================================================
# 6. Validation des valeurs nulles autorisees
# ============================================================

def test_zero_values_allowed(valid_payload):

    valid_payload["torque"] = 0.0

    valid_payload["tool_wear"] = 0

    data = PredictionInput(**valid_payload)

    assert data.torque == 0.0

    assert data.tool_wear == 0


# ============================================================
# 7. Validation du schema de sortie
# ============================================================

@pytest.mark.parametrize(
    "prediction",
    [0, 1]
)
def test_valid_prediction_output(prediction):

    status = (
        "Panne predite"
        if prediction == 1
        else "Aucune panne predite"
    )

    result = PredictionOutput(
        prediction=prediction,
        status=status,
        failure_probability=0.5,
        model_version="V3",
        registry_version="1"
    )

    assert result.prediction == prediction

    assert 0 <= result.failure_probability <= 1


# ============================================================
# 8. Validation des probabilites incorrectes
# ============================================================

@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1]
)
def test_invalid_probability(probability):

    with pytest.raises(ValidationError):

        PredictionOutput(
            prediction=0,
            status="Aucune panne predite",
            failure_probability=probability,
            model_version="V3",
            registry_version="1"
        )


# ============================================================
# 9. Validation du schema HealthResponse
# ============================================================

def test_health_response():

    response = HealthResponse(status="ok")

    assert response.model_dump() == {
        "status": "ok"
    }