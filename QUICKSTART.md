# Krishi Score System - Quick Start Guide

## Overview
Get the Krishi Score prediction system up and running in 5 minutes!

## Prerequisites
- Python 3.8 or higher
- pip package manager

## Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- LightGBM, XGBoost (ML models)
- scikit-learn (preprocessing)
- FastAPI, uvicorn (API server)
- pandas, numpy (data handling)
- optuna (hyperparameter tuning)
- imbalanced-learn (class imbalance)

### 2. Train the Models
```bash
python train_models.py
```

This will:
- Generate 2000 sample farmer records
- Engineer features automatically
- Train LightGBM and XGBoost models
- Create ensemble predictions
- Evaluate performance
- Save models to `models/` directory

**Expected output:**
```
KRISHI SCORE TRAINING PIPELINE
===============================
✓ Generated 2000 farmer records
✓ Features engineered: 45 features
✓ Models trained successfully!

LightGBM - Val RMSE: 45.23, R²: 0.85
XGBoost - Val RMSE: 43.87, R²: 0.86

Models saved to models/
```

## Usage

### Option 1: Python API

```python
import joblib
import pandas as pd

# Load models
score_model = joblib.load('models/krishi_score_model.pkl')
eligibility_model = joblib.load('models/eligibility_model.pkl')
feature_engineer = joblib.load('models/feature_engineer.pkl')

# Farmer data
farmer = {
    'age': 45,
    'total_land_area': 5.0,
    'annual_income': 300000,
    'total_debt': 50000,
    # ... other features
}

# Predict
farmer_df = pd.DataFrame([farmer])
features = feature_engineer.transform(farmer_df)
score = score_model.predict(features)[0]

print(f"Krishi Score: {score:.0f}")
```

Run the example:
```bash
python example_usage.py
```

### Option 2: REST API

#### Start the API Server
```bash
python api/app.py
```

Server starts at `http://localhost:8000`

#### Test the API

**1. Check health:**
```bash
curl http://localhost:8000/health
```

**2. Predict Krishi Score:**
```bash
curl -X POST http://localhost:8000/predict-score \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45,
    "gender": "Male",
    "education_level": "High School",
    "family_size": 5,
    "total_land_area": 5.0,
    "irrigated_land_area": 3.0,
    "land_ownership": "Owned",
    "equipment_count": 2,
    "annual_income": 300000,
    "annual_expenses": 180000,
    "monthly_income": 25000,
    "monthly_loan_payment": 5000,
    "total_debt": 100000,
    "outstanding_debt": 60000,
    "total_credit_limit": 200000,
    "actual_yield": 30,
    "expected_yield": 28,
    "production_costs": 120000,
    "insured_area": 3.0,
    "has_bank_account": true,
    "recent_default": false
  }'
```

Response:
```json
{
  "krishi_score": 725.5,
  "score_category": "Good",
  "lgbm_score": 720.3,
  "xgb_score": 730.7
}
```

**3. Check eligibility:**
```bash
curl -X POST http://localhost:8000/check-eligibility \
  -H "Content-Type: application/json" \
  -d '{ ... same data as above ... }'
```

Response:
```json
{
  "eligible": true,
  "krishi_score": 725.5,
  "probability": 0.87,
  "reason": "Eligible for loan",
  "recommendations": [
    "You are eligible! Maintain good repayment record",
    "Consider enrolling in crop insurance"
  ]
}
```

**4. Interactive API docs:**
Visit `http://localhost:8000/docs` for Swagger UI

## Understanding the Scores

### Krishi Score Categories

| Score | Category | Meaning |
|-------|----------|---------|
| 851-900 | Excellent | Top-tier farmers, minimal risk |
| 751-850 | Very Good | Strong creditworthiness |
| 651-750 | Good | Reliable borrowers |
| 501-650 | Fair | Moderate risk |
| 301-500 | Poor | High risk |
| 0-300 | Very Poor | Very high risk |

### Eligibility Criteria

A farmer must meet ALL of these:
- ✓ Krishi Score ≥ 500
- ✓ Debt-to-Income Ratio < 50%
- ✓ Land Area ≥ 0.5 acres
- ✓ Active Bank Account
- ✓ No Recent Defaults

## Customization

### 1. Adjust Model Parameters

Edit `src/utils/config.py`:
```python
LGBM_SCORE_PARAMS = {
    'num_leaves': 50,      # Increase for more complexity
    'learning_rate': 0.05, # Decrease for better accuracy
    'n_estimators': 200,   # Increase for more training
    # ... other params
}
```

### 2. Change Eligibility Rules

Edit `src/utils/config.py`:
```python
ELIGIBILITY_CONFIG = {
    'min_krishi_score': 500,  # Minimum required score
    'max_debt_to_income_ratio': 0.5,  # Max 50% debt
    'min_land_area': 0.5,  # Minimum 0.5 acres
    # ... other rules
}
```

### 3. Retrain Models
```bash
python train_models.py
```

## Project Structure

```
krishi.ai/
├── train_models.py          # Training pipeline
├── example_usage.py         # Usage examples
├── requirements.txt         # Dependencies
│
├── src/
│   ├── data/
│   │   └── feature_engineering.py  # Feature creation
│   ├── models/
│   │   ├── krishi_score_model.py   # Score prediction
│   │   └── eligibility_model.py    # Eligibility check
│   └── utils/
│       └── config.py               # Configuration
│
├── api/
│   └── app.py                      # FastAPI server
│
└── models/                         # Saved models (created after training)
    ├── krishi_score_model.pkl
    ├── eligibility_model.pkl
    └── feature_engineer.pkl
```

## Troubleshooting

### Issue: "Models not found"
**Solution:** Run `python train_models.py` first

### Issue: "Module not found"
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: API not starting
**Solution:** Check if port 8000 is available:
```bash
# Windows
netstat -ano | findstr :8000

# Linux/Mac
lsof -i :8000
```

### Issue: Poor model performance
**Solution:**
1. Use more real training data
2. Tune hyperparameters in `config.py`
3. Add more relevant features
4. Increase training data size

## Next Steps

1. **Replace sample data** with real farmer data
2. **Fine-tune models** using hyperparameter optimization
3. **Add validation** rules specific to your region
4. **Monitor performance** in production
5. **Collect feedback** and retrain periodically

## Support

- **Documentation:** [README.md](README.md)
- **Design Details:** [KRISHI_SCORE_DESIGN.md](KRISHI_SCORE_DESIGN.md)
- **Flow Diagram:** [FLOW_DIAGRAM.md](FLOW_DIAGRAM.md)

## Quick Reference

```bash
# Train models
python train_models.py

# Test predictions
python example_usage.py

# Start API
python api/app.py

# API docs
http://localhost:8000/docs
```

Happy predicting! 🌾
