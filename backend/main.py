
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.predictor import BertPredictor


logger = logging.getLogger(__name__)

predictor = None


# Load the model once when the API starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor

    try:
        predictor = BertPredictor()
        logger.info("BERT model loaded successfully.")

    except Exception:
        predictor = None
        logger.exception("BERT model could not be loaded.")

    yield

    predictor = None


# Initialize FastAPI
app = FastAPI(
    title="ToxiGuard AI API",
    description="BERT-based Toxic Comment and Hate Speech Detection",
    version="1.0.0",
    lifespan=lifespan
)


# Define the expected input
class PredictionRequest(BaseModel):

    comment: str = Field(
        min_length=1,
        max_length=10000,
        description="Comment to analyze"
    )

    @field_validator("comment")
    @classmethod
    def validate_comment(cls, value):

        if not value.strip():
            raise ValueError("Comment cannot be empty.")

        return value


# Home endpoint
@app.get("/")
def home():

    return {
        "application": "ToxiGuard AI",
        "model": "BERT",
        "version": "1.0.0",
        "documentation": "/docs"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "running",
        "model": "BERT",
        "model_loaded": predictor is not None
    }


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="BERT model is currently unavailable."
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
