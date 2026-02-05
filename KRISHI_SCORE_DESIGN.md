# Krishi Score System Design

## Overview
The Krishi Score is a credit-score-like metric (0-900) that evaluates farmer creditworthiness and agricultural performance for loan eligibility and agricultural services.

---

## 1. Data Requirements

### 1.1 Farmer Profile Data
- **Demographics**
  - Age, Gender, Education Level
  - Years of farming experience
  - Family size and dependents
  - Location (District, State, Pin code)
  - Land ownership status (Owned/Leased/Shared)

- **Land & Assets**
  - Total land area (acres/hectares)
  - Irrigated vs rain-fed land
  - Soil type and quality rating
  - Farm equipment owned (tractor, harvesters, etc.)
  - Livestock count (if applicable)
  - Cold storage/warehouse access

### 1.2 Agricultural Performance Data
- **Crop History (Last 3-5 years)**
  - Crop types grown each season
  - Crop yield per acre
  - Crop rotation practices
  - Organic vs conventional farming
  - Use of modern farming techniques

- **Financial Performance**
  - Annual income from farming
  - Production costs per season
  - Profit margins
  - Income diversification (dairy, poultry, etc.)
  - Market access (direct, through intermediaries, MSP)

### 1.3 Financial Behavior Data
- **Credit History**
  - Previous loans taken (amount, type, source)
  - Loan repayment history (on-time, delayed, defaulted)
  - Number of days delay in repayment (if any)
  - Outstanding debt amount
  - Debt-to-income ratio
  - Credit utilization ratio

- **Banking Behavior**
  - Bank account status (active/inactive)
  - Average monthly balance
  - Transaction frequency
  - Digital payment adoption
  - Savings patterns

### 1.4 Input Usage & Sustainability
- **Agricultural Inputs**
  - Fertilizer usage (quantity, type)
  - Pesticide usage
  - Seed quality (certified/local)
  - Water usage efficiency
  - Investment in soil health

- **Sustainability Practices**
  - Crop insurance adoption
  - Participation in government schemes (PM-KISAN, etc.)
  - Use of weather forecasts
  - Adoption of climate-smart practices
  - Waste management practices

### 1.5 Market & Social Data
- **Market Engagement**
  - Selling price vs MSP
  - Post-harvest losses (%)
  - Access to market information
  - Contract farming participation
  - Export-oriented crops

- **Social & Behavioral**
  - Membership in farmer cooperatives/FPOs
  - Training programs attended
  - Extension service utilization
  - Mobile/internet literacy
  - Complaints/disputes history

### 1.6 External Data (If Available)
- Weather data for farmer's region
- Market price trends
- Regional crop failure rates
- Government subsidy records
- CIBIL score (if available)
- Aadhaar-linked data

---

## 2. Model Architecture

### Model 1: Krishi Score Prediction (Regression)
**Input:** All collected features
**Output:** Continuous score (0-900)

**Components:**
- Score range breakup:
  - 0-300: Very Poor
  - 301-500: Poor
  - 501-650: Fair
  - 651-750: Good
  - 751-850: Very Good
  - 851-900: Excellent

### Model 2: Eligibility Classification (Binary)
**Input:** Krishi Score + Additional features
**Output:** Eligible (1) or Not Eligible (0)

**Eligibility Criteria Factors:**
- Minimum Krishi Score threshold (e.g., 500)
- Debt-to-income ratio < 50%
- No recent loan defaults
- Minimum land holding
- Active bank account
- Crop insurance status

---

## 3. Feature Engineering

### 3.1 Derived Features
```python
# Financial ratios
debt_to_income_ratio = total_debt / annual_income
savings_rate = (income - expenses) / income
loan_burden = monthly_loan_payment / monthly_income

# Agricultural efficiency
yield_efficiency = actual_yield / expected_yield_for_region
income_per_acre = total_income / total_land_area
profit_margin = (income - costs) / income

# Credit behavior
avg_delay_days = total_delay_days / number_of_loans
repayment_consistency = on_time_payments / total_payments
credit_utilization = outstanding_debt / total_credit_limit

# Risk factors
crop_diversification_score = number_of_crop_types / total_seasons
insurance_coverage_ratio = insured_area / total_area
technology_adoption_score = sum(digital_tools_used) / total_available_tools

# Time-based features
farming_experience_years
years_since_last_default
loan_free_months
```

### 3.2 Categorical Encoding
- One-hot encoding for: crop_type, soil_type, education_level
- Label encoding for: land_ownership, region
- Target encoding for: district, state

### 3.3 Scaling
- StandardScaler for numerical features
- MinMaxScaler for ratio features

---

## 4. Model Implementation Flow

### Phase 1: Data Collection & Preparation
```
1. Data Sources Integration
   ├── Farmer registration forms
   ├── Bank transaction APIs
   ├── Government scheme databases
   ├── Weather APIs
   └── Market price databases

2. Data Validation & Cleaning
   ├── Handle missing values
   ├── Remove outliers
   ├── Validate data ranges
   └── Check data consistency

3. Feature Engineering
   ├── Create derived features
   ├── Encode categorical variables
   └── Scale numerical features

4. Train-Test Split (80-20 or 70-30)
```

### Phase 2: Model Training - Krishi Score

```python
# Ensemble approach: Combine LightGBM + XGBoost

Pipeline:
1. Train LightGBM model
   - Objective: regression
   - Metric: RMSE, MAE, R²
   - Hyperparameter tuning (Optuna/GridSearch)

2. Train XGBoost model
   - Objective: reg:squarederror
   - Metric: RMSE, MAE, R²
   - Hyperparameter tuning

3. Ensemble Strategy:
   - Weighted average: 0.5 * LGBM + 0.5 * XGB
   - Or Stacking with meta-learner
   - Or use best performing single model

4. Score Calibration:
   - Ensure output range [0, 900]
   - Apply min-max normalization if needed
```

### Phase 3: Model Training - Eligibility

```python
Pipeline:
1. Feature Set = [krishi_score, key_financial_metrics, risk_flags]

2. Train LightGBM Classifier
   - Objective: binary
   - Metric: AUC-ROC, F1, Precision, Recall
   - Handle class imbalance (SMOTE if needed)

3. Train XGBoost Classifier
   - Objective: binary:logistic
   - Same metrics

4. Ensemble/Selection:
   - Use voting classifier
   - Or select best model based on business metric
   - Optimize for recall (minimize false negatives)
```

### Phase 4: Model Evaluation

```
Krishi Score Model:
├── RMSE, MAE, R² on test set
├── Score distribution analysis
├── Feature importance analysis
└── Error analysis by farmer segments

Eligibility Model:
├── Confusion Matrix
├── Precision, Recall, F1-Score
├── AUC-ROC curve
├── Business metrics (approval rate, default rate)
└── Fairness analysis (across regions, land sizes)
```

### Phase 5: Deployment

```
1. Model Serialization
   ├── Save models (pickle/joblib)
   ├── Save preprocessing pipelines
   └── Version control

2. API Development
   ├── FastAPI/Flask endpoint
   ├── Input validation
   ├── Prediction endpoint
   └── Batch processing support

3. Monitoring
   ├── Track prediction distribution
   ├── Monitor model drift
   ├── Log all predictions
   └── A/B testing framework
```

---

## 5. Implementation Structure

```
krishi-score-system/
├── data/
│   ├── raw/                    # Raw data files
│   ├── processed/              # Cleaned data
│   └── external/               # Weather, market data
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── data_cleaner.py
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── krishi_score_model.py
│   │   ├── eligibility_model.py
│   │   └── ensemble.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── visualizations.py
│   └── utils/
│       ├── config.py
│       └── logger.py
├── api/
│   ├── app.py                 # FastAPI application
│   ├── routes.py
│   └── schemas.py
├── models/
│   ├── krishi_score_lgbm.pkl
│   ├── krishi_score_xgb.pkl
│   ├── eligibility_lgbm.pkl
│   └── preprocessor.pkl
├── tests/
│   └── test_models.py
├── requirements.txt
└── README.md
```

---

## 6. Key Hyperparameters to Tune

### LightGBM
```python
lgbm_params = {
    'objective': 'regression' / 'binary',
    'num_leaves': [31, 50, 70],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 500],
    'max_depth': [-1, 10, 20],
    'min_child_samples': [20, 50, 100],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1, 0.5],
    'reg_lambda': [0, 0.1, 0.5]
}
```

### XGBoost
```python
xgb_params = {
    'objective': 'reg:squarederror' / 'binary:logistic',
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 500],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.1, 0.5],
    'reg_lambda': [1, 1.5, 2]
}
```

---

## 7. Scoring Logic Example

```python
# Weight different components
SCORE_WEIGHTS = {
    'credit_history': 0.35,      # 35% weight
    'financial_performance': 0.25,# 25% weight
    'agricultural_performance': 0.20, # 20% weight
    'sustainability': 0.10,       # 10% weight
    'market_engagement': 0.10     # 10% weight
}

# Each component scored 0-100, then weighted sum scaled to 0-900
```

---

## 8. Business Rules for Eligibility

```python
def check_eligibility(krishi_score, farmer_data):
    # Hard rules
    if krishi_score < 500:
        return False, "Krishi Score below minimum threshold"

    if farmer_data['debt_to_income_ratio'] > 0.5:
        return False, "High debt burden"

    if farmer_data['recent_default'] == True:
        return False, "Recent loan default"

    if farmer_data['land_area'] < 0.5:  # Less than 0.5 acres
        return False, "Insufficient land holding"

    # Model prediction for borderline cases
    model_prediction = eligibility_model.predict(farmer_data)

    return model_prediction, "Model-based decision"
```

---

## 9. Next Steps

1. **Data Collection**: Start gathering historical farmer data
2. **Baseline Model**: Build simple model with available features
3. **Iterate**: Add features incrementally and measure impact
4. **Validate**: Test with domain experts (agricultural officers, bank officials)
5. **Deploy**: Start with pilot program, gather feedback
6. **Monitor**: Track model performance and farmer outcomes
