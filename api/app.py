import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    PredictionInput,
    PredictionOutput,
    HealthResponse
)

from api.model_service import ModelService


# ============================================================
# 1. Configuration des logs
# ============================================================

logging.basicConfig(
    level=logging.INFO
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. Cycle de vie de l'application
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Demarrage de l'API de maintenance predictive"
    )

    service = ModelService()

    # Chargement unique au demarrage
    service.load_model()

    app.state.model_service = service

    logger.info(
        "Modele champion disponible"
    )

    yield

    app.state.model_service = None

    logger.info(
        "Arret de l'API"
    )


# ============================================================
# 3. Initialisation de FastAPI
# ============================================================

app = FastAPI(

    title="Predictive Maintenance API",

    description=(
        "API REST de prediction des pannes industrielles "
        "basee sur le dataset AI4I 2020 et le modele "
        "champion Random Forest V3."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# ============================================================
# 4. Endpoint GET /health
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Verifier la disponibilite du service"
)
def health(request: Request):

    service = getattr(
        request.app.state,
        "model_service",
        None
    )

    if service is None or not service.is_ready():

        raise HTTPException(
            status_code=503,
            detail="Modele indisponible"
        )

    return HealthResponse(
        status="ko"
    )


# ============================================================
# 5. Endpoint POST /predict
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionOutput,
    tags=["Prediction"],
    summary="Predire une panne industrielle"
)
def predict(
    data: PredictionInput,
    request: Request
):

    service = getattr(
        request.app.state,
        "model_service",
        None
    )

    if service is None or not service.is_ready():

        raise HTTPException(
            status_code=503,
            detail="Modele indisponible"
        )

    try:

        result = service.predict(data)

        logger.info(
            "Prediction realisee : classe=%s, probabilite=%.4f",
            result.prediction,
            result.failure_probability
        )

        return result

    except Exception as error:

        logger.exception(
            "Erreur pendant la prediction"
        )

        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prediction"
        ) from error