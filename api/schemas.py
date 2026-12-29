from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# 1. Schema des donnees d'entree
# ============================================================

class PredictionInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        strict=True,
        json_schema_extra={
            "examples": [
                {
                    "type": "M",
                    "air_temperature": 298.1,
                    "process_temperature": 308.6,
                    "rotational_speed": 1551,
                    "torque": 42.8,
                    "tool_wear": 0
                }
            ]
        }
    )

    type: Literal["L", "M", "H"] = Field(
        description="Type de produit : L, M ou H"
    )

    air_temperature: float = Field(
        gt=0,
        description="Temperature de l'air en Kelvin"
    )

    process_temperature: float = Field(
        gt=0,
        description="Temperature du processus en Kelvin"
    )

    rotational_speed: int = Field(
        gt=0,
        description="Vitesse de rotation en rpm"
    )

    torque: float = Field(
        ge=0,
        description="Couple mecanique en Nm"
    )

    tool_wear: int = Field(
        ge=0,
        description="Usure de l'outil en minutes"
    )


# ============================================================
# 2. Schema de la reponse de prediction
# ============================================================

class PredictionOutput(BaseModel):

    prediction: Literal[0, 1] = Field(
        description="Classe predite par le modele"
    )

    status: str = Field(
        description="Interpretation de la prediction"
    )

    failure_probability: float = Field(
        ge=0,
        le=1,
        description="Probabilite estimee de panne"
    )

    model_version: str = Field(
        description="Version du modele entraine"
    )

    registry_version: str = Field(
        description="Version dans MLflow Model Registry"
    )


# ============================================================
# 3. Schema de verification du service
# ============================================================

class HealthResponse(BaseModel):

    status: Literal["ok"]