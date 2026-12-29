import hashlib

from pathlib import Path

import pytest

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from api.schemas import PredictionInput

from api.model_service import (
    ModelService,
    EXPECTED_FEATURES
)


pytestmark = pytest.mark.integration


# ============================================================
# 1. Disponibilite du service
# ============================================================

def test_model_is_ready(model_service):

    assert model_service.is_ready()


# ============================================================
# 2. Verification du pipeline
# ============================================================

def test_model_is_pipeline(model_service):

    assert isinstance(
        model_service.model,
        Pipeline
    )


# ============================================================
# 3. Verification de l'algorithme
# ============================================================

def test_random_forest_classifier(model_service):

    classifier = model_service.model.steps[-1][1]

    assert isinstance(
        classifier,
        RandomForestClassifier
    )


# ============================================================
# 4. Verification des hyperparametres
# ============================================================

def test_model_hyperparameters(model_service):

    classifier = model_service.model.steps[-1][1]

    assert classifier.n_estimators == 150

    assert classifier.max_depth == 10


# ============================================================
# 5. Verification des versions
# ============================================================

def test_model_versions(model_metadata):

    assert model_metadata["training_version"] == "V3"

    assert str(
        model_metadata["registry_version"]
    ) == "1"

    assert model_metadata["alias_at_export"] == "champion"


# ============================================================
# 6. Verification SHA-256
# ============================================================

def test_model_integrity(model_metadata):

    model_path = Path(
        "api/model/champion_model.joblib"
    )

    actual_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    expected_hash = model_metadata["export"]["sha256"]

    assert actual_hash == expected_hash


# ============================================================
# 7. Verification des variables
# ============================================================

def test_model_features(model_service):

    assert model_service.feature_names == EXPECTED_FEATURES

    assert len(model_service.feature_names) == 6

    assert list(
        model_service.model.feature_names_in_
    ) == EXPECTED_FEATURES


# ============================================================
# 8. Verification des classes
# ============================================================

def test_model_classes(model_service):

    classes = list(model_service.model.classes_)

    assert set(classes) == {0, 1}

    assert classes[
        model_service.failure_class_index
    ] == 1


# ============================================================
# 9. Verification de la conversion DataFrame
# ============================================================

def test_prepare_input(
    model_service,
    valid_payload
):

    data = PredictionInput(**valid_payload)

    dataframe = model_service.prepare_input(data)

    assert dataframe.shape == (1, 6)

    assert list(dataframe.columns) == EXPECTED_FEATURES

    assert dataframe.iloc[0]["Type"] == "M"

    assert dataframe.iloc[0]["Torque [Nm]"] == 42.8


# ============================================================
# 10. Verification des quatre predictions de reference
# ============================================================

@pytest.mark.parametrize(
    "index",
    range(4)
)
def test_reference_predictions(
    model_service,
    reference_examples,
    payload_factory,
    index
):

    example = reference_examples[index]

    payload = payload_factory(
        example["input"]
    )

    data = PredictionInput(**payload)

    result = model_service.predict(data)

    assert result.prediction == example[
        "expected_prediction"
    ]

    assert result.failure_probability == pytest.approx(
        example["expected_failure_probability"],
        rel=1e-9,
        abs=1e-12
    )

    assert result.model_version == "V3"

    assert result.registry_version == "1"


# ============================================================
# 11. Verification de la stabilite des predictions
# ============================================================

def test_prediction_is_reproducible(
    model_service,
    valid_payload
):

    data = PredictionInput(**valid_payload)

    first = model_service.predict(data)

    second = model_service.predict(data)

    assert first.prediction == second.prediction

    assert first.failure_probability == pytest.approx(
        second.failure_probability,
        rel=1e-9,
        abs=1e-12
    )


# ============================================================
# 12. Service non initialise
# ============================================================

def test_uninitialized_service(valid_payload):

    service = ModelService()

    assert not service.is_ready()

    data = PredictionInput(**valid_payload)

    with pytest.raises(
        RuntimeError,
        match="Le modele n'est pas disponible"
    ):

        service.predict(data)