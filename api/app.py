"""
FastAPI Application for Krishi Score System
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.krishi_score_model import KrishiScoreModel
from src.models.eligibility_model import EligibilityModel
from src.data.feature_engineering import FeatureEngineer

# Configuration from environment
API_HOST = os.getenv('API_HOST', '0.0.0.0')
API_PORT = int(os.getenv('API_PORT', 8000))
MODEL_DIR = os.getenv('MODEL_DIR', 'models')
ENVIRONMENT = os.getenv('ENVIRONMENT', 'production')
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'

# Initialize FastAPI app
app = FastAPI(
    title="Krishi Score API",
    description="API for predicting farmer creditworthiness and loan eligibility",
    version="1.0.0",
    debug=DEBUG
)

# Global variables for models
krishi_score_model = None
eligibility_model = None
feature_engineer = None


# Pydantic models for request/response
class FarmerData(BaseModel):
    """Input schema for farmer data"""
    # Demographics
    age: int = Field(..., ge=18, le=100)
    gender: str
    education_level: str
    farming_experience_years: Optional[int] = 0
    family_size: int

    # Land & Assets
    total_land_area: float = Field(..., gt=0)
    irrigated_land_area: float = 0
    land_ownership: str
    equipment_count: int = 0

    # Financial
    annual_income: float = Field(..., ge=0)
    annual_expenses: float = 0
    monthly_income: float = 0
    monthly_loan_payment: float = 0
    total_debt: float = 0
    outstanding_debt: float = 0
    total_credit_limit: float = 1

    # Agricultural
    actual_yield: float = 0
    expected_yield: float = 1
    production_costs: float = 0

    # Credit History
    total_delay_days: Optional[int] = 0
    number_of_loans: Optional[int] = 0
    on_time_payments: Optional[int] = 0
    total_payments: Optional[int] = 1
    num_defaults: Optional[int] = 0

    # Sustainability
    insured_area: float = 0
    uses_mobile_app: bool = False
    uses_weather_forecast: bool = False
    uses_market_info: bool = False

    # Additional
    has_bank_account: bool = True
    recent_default: bool = False


class KrishiScoreResponse(BaseModel):
    """Response schema for Krishi score prediction"""
    krishi_score: float
    score_category: str
    lgbm_score: float
    xgb_score: float


class EligibilityResponse(BaseModel):
    """Response schema for eligibility check"""
    eligible: bool
    krishi_score: float
    probability: float
    reason: str
    recommendations: List[str]


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    farmers: List[FarmerData]


# Startup event to load models
@app.on_event("startup")
async def load_models():
    """Load trained models on startup"""
    global krishi_score_model, eligibility_model, feature_engineer

    # Get model paths from environment or use defaults
    base_dir = Path(__file__).parent.parent
    model_dir = base_dir / MODEL_DIR

    krishi_score_path = os.getenv('KRISHI_SCORE_MODEL_PATH', model_dir / "krishi_score_model.pkl")
    eligibility_path = os.getenv('ELIGIBILITY_MODEL_PATH', model_dir / "eligibility_model.pkl")
    feature_eng_path = os.getenv('FEATURE_ENGINEER_PATH', model_dir / "feature_engineer.pkl")

    try:
        # Load models
        krishi_score_model = joblib.load(krishi_score_path)
        eligibility_model = joblib.load(eligibility_path)
        feature_engineer = joblib.load(feature_eng_path)

        print(f"✓ Models loaded successfully from {model_dir}!")
        print(f"  Environment: {ENVIRONMENT}")
        print(f"  Debug mode: {DEBUG}")

    except FileNotFoundError as e:
        print(f"⚠ Model files not found: {e}")
        print("  Please train models first using: python train_models.py")
        # Initialize empty models for development
        krishi_score_model = KrishiScoreModel()
        eligibility_model = EligibilityModel()
        feature_engineer = FeatureEngineer()


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Krishi Score API",
        "version": "1.0.0",
        "endpoints": {
            "predict_score": "/predict-score",
            "check_eligibility": "/check-eligibility",
            "batch_predict": "/batch-predict",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    models_loaded = all([
        krishi_score_model is not None,
        eligibility_model is not None,
        feature_engineer is not None
    ])

    return {
        "status": "healthy" if models_loaded else "models_not_loaded",
        "models_loaded": models_loaded
    }


@app.post("/predict-score", response_model=KrishiScoreResponse)
async def predict_krishi_score(farmer: FarmerData):
    """
    Predict Krishi Score for a farmer
    """
    if krishi_score_model is None or not krishi_score_model.is_fitted:
        raise HTTPException(status_code=503, detail="Krishi Score model not loaded")

    try:
        # Convert to DataFrame
        farmer_df = pd.DataFrame([farmer.dict()])

        # Feature engineering
        farmer_features = feature_engineer.transform(farmer_df)

        # Get predictions
        ensemble_score = krishi_score_model.predict(farmer_features)[0]
        lgbm_score = krishi_score_model.predict_lgbm(farmer_features)[0]
        xgb_score = krishi_score_model.predict_xgboost(farmer_features)[0]

        # Get category
        category = krishi_score_model.get_score_category(ensemble_score)

        return KrishiScoreResponse(
            krishi_score=float(ensemble_score),
            score_category=category,
            lgbm_score=float(lgbm_score),
            xgb_score=float(xgb_score)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/check-eligibility", response_model=EligibilityResponse)
async def check_eligibility(farmer: FarmerData):
    """
    Check farmer eligibility for loans
    """
    if eligibility_model is None or not eligibility_model.is_fitted:
        raise HTTPException(status_code=503, detail="Eligibility model not loaded")

    try:
        # First get Krishi score
        farmer_df = pd.DataFrame([farmer.dict()])
        farmer_features = feature_engineer.transform(farmer_df)

        krishi_score = krishi_score_model.predict(farmer_features)[0]

        # Add krishi_score to farmer data
        farmer_dict = farmer.dict()
        farmer_dict['krishi_score'] = krishi_score

        # Check business rules first
        eligible_by_rules, rule_reason = eligibility_model.check_eligibility_with_rules(farmer_dict)

        if not eligible_by_rules:
            return EligibilityResponse(
                eligible=False,
                krishi_score=float(krishi_score),
                probability=0.0,
                reason=rule_reason,
                recommendations=get_recommendations(farmer_dict, False)
            )

        # Get model prediction
        eligibility_features = feature_engineer.transform(pd.DataFrame([farmer_dict]))
        prediction_proba = eligibility_model.predict_proba(eligibility_features)[0]
        prediction = eligibility_model.predict(eligibility_features, use_business_rules=False)[0]

        eligible = bool(prediction == 1)
        probability = float(prediction_proba[1])

        reason = "Eligible for loan" if eligible else "Not eligible based on risk assessment"

        return EligibilityResponse(
            eligible=eligible,
            krishi_score=float(krishi_score),
            probability=probability,
            reason=reason,
            recommendations=get_recommendations(farmer_dict, eligible)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Eligibility check error: {str(e)}")


@app.post("/batch-predict")
async def batch_predict(request: BatchPredictionRequest):
    """
    Batch prediction for multiple farmers
    """
    if krishi_score_model is None or eligibility_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        results = []

        for farmer in request.farmers:
            # Get Krishi score
            farmer_df = pd.DataFrame([farmer.dict()])
            farmer_features = feature_engineer.transform(farmer_df)

            krishi_score = krishi_score_model.predict(farmer_features)[0]
            category = krishi_score_model.get_score_category(krishi_score)

            # Check eligibility
            farmer_dict = farmer.dict()
            farmer_dict['krishi_score'] = krishi_score

            eligible_by_rules, rule_reason = eligibility_model.check_eligibility_with_rules(farmer_dict)

            if eligible_by_rules:
                eligibility_features = feature_engineer.transform(pd.DataFrame([farmer_dict]))
                prediction_proba = eligibility_model.predict_proba(eligibility_features)[0]
                prediction = eligibility_model.predict(eligibility_features)[0]
                eligible = bool(prediction == 1)
                probability = float(prediction_proba[1])
            else:
                eligible = False
                probability = 0.0

            results.append({
                "krishi_score": float(krishi_score),
                "score_category": category,
                "eligible": eligible,
                "probability": probability
            })

        return {"predictions": results, "count": len(results)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


def get_recommendations(farmer_data: Dict, is_eligible: bool) -> List[str]:
    """Generate recommendations based on farmer data"""
    recommendations = []

    krishi_score = farmer_data.get('krishi_score', 0)
    debt_ratio = farmer_data.get('total_debt', 0) / (farmer_data.get('annual_income', 1) + 1)

    if krishi_score < 500:
        recommendations.append("Focus on improving credit history by timely loan repayments")
        recommendations.append("Consider joining farmer producer organizations (FPOs)")

    if debt_ratio > 0.4:
        recommendations.append("Work on reducing existing debt before taking new loans")

    if farmer_data.get('insured_area', 0) == 0:
        recommendations.append("Enroll in crop insurance (PM Fasal Bima Yojana)")

    if not farmer_data.get('uses_weather_forecast', False):
        recommendations.append("Use weather forecasting apps for better planning")

    if farmer_data.get('irrigated_land_area', 0) / farmer_data.get('total_land_area', 1) < 0.3:
        recommendations.append("Consider drip irrigation or other water conservation methods")

    if is_eligible:
        recommendations.append("You are eligible! Maintain good repayment record to improve score further")
    else:
        recommendations.append("Work on the areas mentioned above to improve eligibility")

    return recommendations


if __name__ == "__main__":
    import uvicorn

    # Get configuration from environment
    reload = os.getenv('API_RELOAD', 'False').lower() == 'true'
    workers = int(os.getenv('API_WORKERS', 1))

    print(f"\n🚀 Starting Krishi Score API Server")
    print(f"   Host: {API_HOST}")
    print(f"   Port: {API_PORT}")
    print(f"   Environment: {ENVIRONMENT}")
    print(f"   Reload: {reload}")
    print(f"\n📖 API Documentation: http://{API_HOST}:{API_PORT}/docs\n")

    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        reload=reload,
        workers=workers if not reload else 1
    )
