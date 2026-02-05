# Krishi Score System

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Status](https://img.shields.io/badge/status-active-success.svg)]()

A machine learning system to predict **Krishi Score** (0-900) for farmers and determine their **loan eligibility**, similar to a credit score system.

> **Krishi** (कृषि) means "Agriculture" in Hindi. This system helps evaluate farmer creditworthiness using ML models trained on agricultural performance, financial behavior, and sustainability practices.

## Overview

The Krishi Score System uses ensemble machine learning models (LightGBM + XGBoost) to:
1. **Predict Krishi Score**: A credit-like score (0-900) based on agricultural performance, financial behavior, and sustainability practices
2. **Determine Eligibility**: Binary classification to decide if a farmer is eligible for loans

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Data Requirements](#data-requirements)
- [Usage](#usage)
- [API Usage](#api-usage)
- [Configuration](#configuration)
- [Model Details](#model-configuration)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [License](#license)

## Features

- Ensemble modeling with LightGBM and XGBoost
- Comprehensive feature engineering pipeline
- Business rules integration with ML predictions
- RESTful API for easy integration
- Hyperparameter tuning with Optuna
- Cross-validation and detailed evaluation metrics
- Class imbalance handling with SMOTE

## Project Structure

```
krishi.ai/
├── data/
│   ├── raw/                    # Raw farmer data
│   └── processed/              # Processed features
├── src/
│   ├── data/
│   │   └── feature_engineering.py  # Feature engineering pipeline
│   ├── models/
│   │   ├── krishi_score_model.py   # Score prediction model
│   │   └── eligibility_model.py    # Eligibility classification model
│   └── utils/
│       └── config.py               # Configuration and parameters
├── api/
│   └── app.py                      # FastAPI application
├── notebooks/
│   └── training_pipeline.ipynb     # Training notebook
├── models/                         # Saved trained models
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
```bash
cd krishi.ai
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings (optional)
```

## Quick Start

Get the system running in 3 commands:

```bash
# 1. Train the models (generates sample data automatically)
python train_models.py

# 2. Run the API server
python run.py

# 3. Open your browser to http://localhost:8000/docs
```

That's it! The API is now running with trained models.

### Alternative: Test predictions directly

```bash
# Run example predictions
python example_usage.py
```

## Data Requirements

The system requires the following categories of data:

### 1. Farmer Profile
- Age, gender, education level
- Farming experience years
- Land ownership and area
- Equipment and assets

### 2. Financial Data
- Annual income and expenses
- Debt information
- Credit history
- Banking behavior

### 3. Agricultural Performance
- Crop yield and types
- Production costs
- Land utilization
- Farming practices

### 4. Sustainability
- Insurance coverage
- Technology adoption
- Government scheme participation

See [KRISHI_SCORE_DESIGN.md](KRISHI_SCORE_DESIGN.md) for complete data requirements.

## Usage

### Training the Models

```python
import pandas as pd
from src.models.krishi_score_model import KrishiScoreModel
from src.models.eligibility_model import EligibilityModel
from src.data.feature_engineering import FeatureEngineer
from sklearn.model_selection import train_test_split
import joblib

# Load your data
df = pd.read_csv('data/raw/farmers_data.csv')

# Separate features and targets
# For Krishi Score
X = df.drop(['farmer_id', 'krishi_score', 'eligible'], axis=1)
y_score = df['krishi_score']
y_eligible = df['eligible']

# Split data
X_train, X_test, y_train_score, y_test_score = train_test_split(
    X, y_score, test_size=0.2, random_state=42
)

# Feature Engineering
feature_engineer = FeatureEngineer()
X_train_features = feature_engineer.fit_transform(X_train)
X_test_features = feature_engineer.transform(X_test)

# Train Krishi Score Model
score_model = KrishiScoreModel(ensemble_method='weighted_average')
score_model.train(X_train_features, y_train_score, X_test_features, y_test_score)

# Evaluate
metrics = score_model.evaluate(X_test_features, y_test_score)
print(metrics)

# Save model
joblib.dump(score_model, 'models/krishi_score_model.pkl')
joblib.dump(feature_engineer, 'models/feature_engineer.pkl')

# Train Eligibility Model
# Add predicted Krishi scores to training data
train_scores = score_model.predict(X_train_features)
test_scores = score_model.predict(X_test_features)

X_train_with_score = X_train.copy()
X_train_with_score['krishi_score'] = train_scores
X_test_with_score = X_test.copy()
X_test_with_score['krishi_score'] = test_scores

# Get eligibility labels
_, _, y_train_eligible, y_test_eligible = train_test_split(
    X, y_eligible, test_size=0.2, random_state=42
)

# Feature engineering
X_train_elig_features = feature_engineer.transform(X_train_with_score)
X_test_elig_features = feature_engineer.transform(X_test_with_score)

# Train eligibility model
eligibility_model = EligibilityModel(use_voting=True)
eligibility_model.train(
    X_train_elig_features, y_train_eligible,
    X_test_elig_features, y_test_eligible,
    handle_imbalance=True
)

# Evaluate
results = eligibility_model.evaluate(X_test_elig_features, y_test_eligible)

# Save model
joblib.dump(eligibility_model, 'models/eligibility_model.pkl')
```

### Making Predictions

```python
import joblib
import pandas as pd

# Load models
score_model = joblib.load('models/krishi_score_model.pkl')
eligibility_model = joblib.load('models/eligibility_model.pkl')
feature_engineer = joblib.load('models/feature_engineer.pkl')

# Prepare farmer data
farmer_data = {
    'age': 45,
    'total_land_area': 5.0,
    'annual_income': 250000,
    'total_debt': 50000,
    # ... other features
}

farmer_df = pd.DataFrame([farmer_data])

# Feature engineering
farmer_features = feature_engineer.transform(farmer_df)

# Predict Krishi Score
krishi_score = score_model.predict(farmer_features)[0]
print(f"Krishi Score: {krishi_score:.0f}")

# Check eligibility
farmer_data['krishi_score'] = krishi_score
farmer_with_score = feature_engineer.transform(pd.DataFrame([farmer_data]))

eligible = eligibility_model.predict(farmer_with_score)[0]
probability = eligibility_model.predict_proba(farmer_with_score)[0][1]

print(f"Eligible: {bool(eligible)}")
print(f"Probability: {probability:.2%}")
```

## API Usage

### Start the API Server

```bash
cd api
python app.py
```

The API will be available at `http://localhost:8000`

### API Documentation

Visit `http://localhost:8000/docs` for interactive API documentation.

### Endpoints

#### 1. Predict Krishi Score

```bash
curl -X POST "http://localhost:8000/predict-score" \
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
    "annual_income": 250000,
    "annual_expenses": 150000,
    "monthly_income": 20000,
    "monthly_loan_payment": 5000,
    "total_debt": 50000,
    "outstanding_debt": 30000,
    "total_credit_limit": 100000,
    "actual_yield": 25,
    "expected_yield": 30,
    "production_costs": 100000,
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

#### 2. Check Eligibility

```bash
curl -X POST "http://localhost:8000/check-eligibility" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45,
    ...
  }'
```

Response:
```json
{
  "eligible": true,
  "krishi_score": 725.5,
  "probability": 0.87,
  "reason": "Eligible for loan",
  "recommendations": [
    "You are eligible! Maintain good repayment record to improve score further",
    "Consider enrolling in crop insurance"
  ]
}
```

## Model Configuration

### Score Categories

| Score Range | Category |
|-------------|----------|
| 0-300 | Very Poor |
| 301-500 | Poor |
| 501-650 | Fair |
| 651-750 | Good |
| 751-850 | Very Good |
| 851-900 | Excellent |

### Eligibility Criteria

- Minimum Krishi Score: 500
- Maximum Debt-to-Income Ratio: 0.5
- Minimum Land Area: 0.5 acres
- Active Bank Account: Required
- No Recent Defaults: Required

Edit these in [src/utils/config.py](src/utils/config.py)

## Hyperparameter Tuning

```python
# Tune LightGBM for Krishi Score
best_params = score_model.tune_hyperparameters(
    X_train, y_train, X_val, y_val,
    n_trials=100,
    model_type='lgbm'
)

# Tune XGBoost for Eligibility
best_params = eligibility_model.tune_hyperparameters(
    X_train, y_train, X_val, y_val,
    n_trials=100,
    model_type='xgb'
)
```

## Evaluation Metrics

### Krishi Score Model
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score
- Score distribution analysis

### Eligibility Model
- Accuracy
- Precision, Recall, F1-Score
- AUC-ROC
- Confusion Matrix
- Business impact metrics

## Feature Importance

```python
# Get feature importance
importance = score_model.get_feature_importance(feature_names=X.columns)
print(importance.head(20))

# Visualize
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 8))
sns.barplot(data=importance.head(20), x='avg_importance', y='feature')
plt.title('Top 20 Most Important Features')
plt.tight_layout()
plt.show()
```

## Cross-Validation

```python
# Perform cross-validation
cv_results = score_model.cross_validate(X_train, y_train, cv=5)
print(f"Mean CV Score: {cv_results['lgbm_cv_scores'].mean():.2f}")

cv_results = eligibility_model.cross_validate(X_train, y_train_eligible, cv=5)
print(f"Mean CV AUC: {cv_results['lgbm_cv_scores'].mean():.4f}")
```

## Deployment

### Docker (Optional)

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t krishi-score-api .
docker run -p 8000:8000 krishi-score-api
```

## Performance Optimization

1. **Feature Selection**: Use feature importance to remove low-impact features
2. **Model Compression**: Use quantization for deployment
3. **Caching**: Cache frequent predictions
4. **Batch Processing**: Process multiple farmers at once
5. **Model Monitoring**: Track prediction distribution and model drift

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License

## Contact

For questions or support, please open an issue on GitHub.

## Citation

If you use this system in your research, please cite:

```
@software{krishi_score_2024,
  title={Krishi Score System: ML-based Credit Scoring for Farmers},
  author={Your Name},
  year={2024}
}
```

## Acknowledgments

- LightGBM and XGBoost development teams
- Agricultural domain experts
- Open-source community

## Future Enhancements

- [ ] Deep learning models for unstructured data (satellite imagery)
- [ ] Real-time data integration (weather, market prices)
- [ ] Multi-language support
- [ ] Mobile app integration
- [ ] Explainable AI (SHAP values) for transparency
- [ ] A/B testing framework
- [ ] Automated model retraining pipeline
