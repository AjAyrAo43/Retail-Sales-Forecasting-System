"""
Rossmann Store Sales Prediction API
FastAPI backend for predicting daily store sales using XGBoost.
"""

import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal

# ======================================================
# Logging Setup
# ======================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ======================================================
# Model Loading
# ======================================================
xgb_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global xgb_model

    logger.info("Loading XGBoost model...")
    xgb_model = xgb.Booster()
    xgb_model.load_model("xgboost.json")
    logger.info("XGBoost model loaded successfully")

    yield

    logger.info("Shutting down API...")


# ======================================================
# App Initialization
# ======================================================
app = FastAPI(
    title="Rossmann Sales Prediction API",
    description="Predict daily store sales using XGBoost model",
    version="2.0.0",
    lifespan=lifespan
)

# CORS Middleware for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================
# Input Schema
# ======================================================
class SalesInput(BaseModel):
    """Input schema for Rossmann sales prediction."""

    Store: int = Field(..., description="Unique store identifier", examples=[1])
    Date: str = Field(..., description="Date in YYYY-MM-DD format", examples=["2015-07-31"])
    CompetitionDistance: float = Field(..., description="Distance to competitor (m)", examples=[1270.0])
    CompetitionOpenSinceMonth: int = Field(..., ge=1, le=12, examples=[9])
    CompetitionOpenSinceYear: int = Field(..., examples=[2008])
    Promo: int = Field(..., ge=0, le=1, examples=[1])
    Promo2: int = Field(..., ge=0, le=1, examples=[1])
    Promo2SinceWeek: int = Field(..., ge=1, le=52, examples=[13])
    Promo2SinceYear: int = Field(..., examples=[2010])
    StateHoliday: Literal["0", "a", "b", "c"] = Field(..., examples=["0"])
    SchoolHoliday: int = Field(..., ge=0, le=1, examples=[1])
    StoreType: Literal["a", "b", "c", "d"] = Field(..., examples=["a"])
    Assortment: Literal["a", "b", "c"] = Field(..., examples=["a"])


# ======================================================
# Feature Engineering
# ======================================================
FEATURES = [
    'Store', 'CompetitionDistance',
    'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
    'Promo', 'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear',
    'StateHoliday', 'SchoolHoliday',
    'StoreType', 'Assortment',
    'Year', 'Month', 'Day', 'DayOfWeek', 'WeekOfYear',
    'CompetitionOpen', 'PromoOpen', 'IsPromoMonth'
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Convert raw input into model-ready numerical features."""
    data = data.copy()
    data['Date'] = pd.to_datetime(data['Date'])

    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day
    data['DayOfWeek'] = data['Date'].dt.dayofweek
    data['WeekOfYear'] = data['Date'].dt.isocalendar().week.astype(int)

    data['CompetitionOpen'] = (
        12 * (data['Year'] - data['CompetitionOpenSinceYear']) +
        (data['Month'] - data['CompetitionOpenSinceMonth'])
    ).clip(lower=0)

    data['PromoOpen'] = (
        12 * (data['Year'] - data['Promo2SinceYear']) +
        (data['WeekOfYear'] - data['Promo2SinceWeek']) / 4.0
    ).clip(lower=0)

    data['StoreType'] = data['StoreType'].map({'a': 1, 'b': 2, 'c': 3, 'd': 4})
    data['Assortment'] = data['Assortment'].map({'a': 1, 'b': 2, 'c': 3})
    data['StateHoliday'] = data['StateHoliday'].map({'0': 0, 'a': 1, 'b': 2, 'c': 3})
    data['IsPromoMonth'] = 0

    return data[FEATURES]


# ======================================================
# Endpoints
# ======================================================
@app.get("/", tags=["Info"])
async def root():
    """API root endpoint."""
    return {"message": "Rossmann Sales Prediction API", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint for Docker/Kubernetes."""
    return {
        "status": "healthy" if xgb_model is not None else "unhealthy",
        "model": "XGBoost",
        "version": "2.0.0"
    }


@app.post("/predict", summary="Predict store sales", tags=["Prediction"])
async def predict_sales(payload: SalesInput):
    """Predict sales for a single store on a given date using XGBoost."""
    try:
        if xgb_model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        df = pd.DataFrame([payload.model_dump()])
        X = build_features(df)

        dmatrix = xgb.DMatrix(X)
        log_pred = xgb_model.predict(dmatrix)[0]

        sales = float(np.expm1(log_pred))
        sales = max(sales, 0)

        logger.info(f"Prediction: Store {payload.Store}, Date {payload.Date}, Sales: {sales:.2f}")

        return {
            "model_used": "xgb",
            "predicted_sales": round(sales, 2),
            "store_id": payload.Store,
            "date": payload.Date
        }

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
