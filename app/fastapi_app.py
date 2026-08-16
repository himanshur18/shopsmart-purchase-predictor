"""
FastAPI backend for the ShopSmart purchase-intent model.

Run with:  uvicorn app.fastapi_app:app --reload
Docs at:   http://localhost:8000/docs
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_pipeline, predict_one

app = FastAPI(
    title="ShopSmart Purchase Prediction API",
    description="Predicts whether an e-commerce browsing session will end in a purchase.",
    version="1.0.0",
)


class Session(BaseModel):
    Administrative: int = Field(0, ge=0)
    Administrative_Duration: float = Field(0, ge=0)
    Informational: int = Field(0, ge=0)
    Informational_Duration: float = Field(0, ge=0)
    ProductRelated: int = Field(0, ge=0)
    ProductRelated_Duration: float = Field(0, ge=0)
    BounceRates: float = Field(0, ge=0, le=1)
    ExitRates: float = Field(0, ge=0, le=1)
    PageValues: float = Field(0, ge=0)
    SpecialDay: float = Field(0, ge=0, le=1)
    Month: str
    OperatingSystems: int = Field(..., ge=1)
    Browser: int = Field(..., ge=1)
    Region: int = Field(..., ge=1)
    TrafficType: int = Field(..., ge=1)
    VisitorType: str
    Weekend: int = Field(..., ge=0, le=1)

    class Config:
        json_schema_extra = {
            "example": {
                "Administrative": 2, "Administrative_Duration": 40.0,
                "Informational": 0, "Informational_Duration": 0.0,
                "ProductRelated": 20, "ProductRelated_Duration": 500.0,
                "BounceRates": 0.02, "ExitRates": 0.04, "PageValues": 5.0,
                "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2,
                "Browser": 2, "Region": 1, "TrafficType": 2,
                "VisitorType": "Returning_Visitor", "Weekend": 0,
            }
        }


class PredictionResponse(BaseModel):
    will_purchase: bool
    purchase_probability: float


@app.on_event("startup")
def warm_up_model():
    try:
        load_pipeline()
    except FileNotFoundError as e:
        raise RuntimeError(str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(session: Session):
    try:
        return predict_one(session.dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
