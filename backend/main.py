import logging
from typing import Literal
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.predictor import BertPredictor, AlbertPredictor


logger = logging.getLogger(__name__)

predictors = {}

MODEL_CLASSES = {
    "BERT": BertPredictor,
    "ALBERT": AlbertPredictor
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    for name, predictor_class in MODEL_CLASSES.items():

        try:
            predictors[name] = predictor_class()
            logger.info("%s model loaded successfully.", name)

        except Exception:
            logger.exception("%s model could not be loaded.", name)

    yield

    predictors.clear()


app = FastAPI(
    title="ToxiGuard AI API",
    description="BERT and ALBERT Toxic Comment and Hate Speech Detection",
    version="2.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):

    comment: str = Field(
        min_length=1,
        max_length=10000,
        description="Comment to analyze"
    )

    model: Literal["BERT", "ALBERT"] = Field(
        default="BERT",
        description="Select the classification model"
    )

    @field_validator("comment")
    @classmethod
    def validate_comment(cls, value):

        if not value.strip():
            raise ValueError("Comment cannot be empty.")

        return value


@app.get("/")
def home():

    return {
        "application": "ToxiGuard AI",
        "model": "BERT",
        "available_models": list(MODEL_CLASSES),
        "version": "2.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health():

    return {
        "status": "running",
        "model": "BERT",
        "model_loaded": "BERT" in predictors,
        "models": {
            name: name in predictors
            for name in MODEL_CLASSES
        }
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    predictor = predictors.get(request.model)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"{request.model} model is currently unavailable."
        )

    try:
        return predictor.predict(request.comment)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="An error occurred during prediction."
        )
