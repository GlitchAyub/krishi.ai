# Krishi Score System Flow Diagram

## Overall System Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA COLLECTION                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Farmer     │  │   Banking    │  │  Government  │          │
│  │   Profile    │  │   Data       │  │   Schemes    │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                  │                  │                   │
│         └──────────────────┴──────────────────┘                  │
│                            │                                      │
│  ┌──────────────┐  ┌──────┴───────┐  ┌──────────────┐          │
│  │  Agricultural│  │    Market    │  │   Weather    │          │
│  │  Performance │  │     Data     │  │     Data     │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                  │                  │                   │
│         └──────────────────┴──────────────────┘                  │
│                            │                                      │
└────────────────────────────┼──────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPROCESSING                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  1. Data Validation & Cleaning                             │ │
│  │     • Handle missing values                                │ │
│  │     • Remove outliers                                      │ │
│  │     • Validate ranges                                      │ │
│  └────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│  ┌────────────────────────▼──────────────────────────────────┐ │
│  │  2. Feature Engineering                                    │ │
│  │     • Create financial ratios                              │ │
│  │     • Calculate efficiency metrics                         │ │
│  │     • Generate risk scores                                 │ │
│  └────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│  ┌────────────────────────▼──────────────────────────────────┐ │
│  │  3. Encoding & Scaling                                     │ │
│  │     • Categorical encoding                                 │ │
│  │     • Feature scaling                                      │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                   │
└────────────────────────────┬──────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL TRAINING PIPELINE                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              KRISHI SCORE PREDICTION MODEL                 │ │
│  │                    (Regression)                            │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │                                                            │ │
│  │   ┌──────────────────┐         ┌──────────────────┐      │ │
│  │   │   LightGBM       │         │    XGBoost       │      │ │
│  │   │   Regressor      │         │   Regressor      │      │ │
│  │   │                  │         │                  │      │ │
│  │   │  • num_leaves    │         │  • max_depth     │      │ │
│  │   │  • learning_rate │         │  • learning_rate │      │ │
│  │   │  • n_estimators  │         │  • n_estimators  │      │ │
│  │   └────────┬─────────┘         └────────┬─────────┘      │ │
│  │            │                             │                │ │
│  │            └──────────┬──────────────────┘                │ │
│  │                       │                                   │ │
│  │                       ▼                                   │ │
│  │            ┌─────────────────────┐                       │ │
│  │            │  ENSEMBLE METHOD    │                       │ │
│  │            │  • Weighted Average │                       │ │
│  │            │  • Stacking         │                       │ │
│  │            │  • Best Model       │                       │ │
│  │            └──────────┬──────────┘                       │ │
│  │                       │                                   │ │
│  │                       ▼                                   │ │
│  │            ┌─────────────────────┐                       │ │
│  │            │  KRISHI SCORE       │                       │ │
│  │            │  (0 - 900)          │                       │ │
│  │            └──────────┬──────────┘                       │ │
│  └────────────────────────┼────────────────────────────────┘ │
│                           │                                    │
└───────────────────────────┼────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │           ELIGIBILITY CLASSIFICATION MODEL                 │ │
│  │                    (Binary)                                │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │                                                            │ │
│  │  Input Features:                                          │ │
│  │  ┌──────────────────────────────────────────────────────┐│ │
│  │  │ • Krishi Score (from above)                          ││ │
│  │  │ • Debt-to-income ratio                               ││ │
│  │  │ • Recent default flag                                ││ │
│  │  │ • Land area                                          ││ │
│  │  │ • Bank account status                                ││ │
│  │  │ • Insurance status                                   ││ │
│  │  └──────────────────────────────────────────────────────┘│ │
│  │                       │                                   │ │
│  │   ┌───────────────────┴────────────────┐                │ │
│  │   │                                    │                │ │
│  │   ▼                                    ▼                │ │
│  │ ┌──────────────────┐      ┌──────────────────┐         │ │
│  │ │   LightGBM       │      │    XGBoost       │         │ │
│  │ │   Classifier     │      │   Classifier     │         │ │
│  │ │                  │      │                  │         │ │
│  │ │ • binary obj     │      │ • binary:logistic│         │ │
│  │ │ • scale_pos_wt   │      │ • scale_pos_wt   │         │ │
│  │ └────────┬─────────┘      └────────┬─────────┘         │ │
│  │          │                          │                   │ │
│  │          └───────────┬──────────────┘                   │ │
│  │                      │                                   │ │
│  │                      ▼                                   │ │
│  │           ┌─────────────────────┐                       │ │
│  │           │  VOTING CLASSIFIER  │                       │ │
│  │           │  or Best Model      │                       │ │
│  │           └──────────┬──────────┘                       │ │
│  │                      │                                   │ │
│  │                      ▼                                   │ │
│  │           ┌─────────────────────┐                       │ │
│  │           │  Business Rules     │                       │ │
│  │           │  Validation         │                       │ │
│  │           │  • Min score = 500  │                       │ │
│  │           │  • Max debt ratio   │                       │ │
│  │           │  • No defaults      │                       │ │
│  │           └──────────┬──────────┘                       │ │
│  │                      │                                   │ │
│  │                      ▼                                   │ │
│  │           ┌─────────────────────┐                       │ │
│  │           │  ELIGIBLE: YES/NO   │                       │ │
│  │           │  + Reason           │                       │ │
│  │           └──────────┬──────────┘                       │ │
│  └────────────────────────┼────────────────────────────────┘ │
│                           │                                    │
└───────────────────────────┼────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL EVALUATION                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌────────────────────────┐   ┌────────────────────────┐        │
│  │  Krishi Score Model    │   │  Eligibility Model     │        │
│  │  ─────────────────     │   │  ────────────────      │        │
│  │  • RMSE, MAE, R²       │   │  • Accuracy            │        │
│  │  • Score distribution  │   │  • Precision, Recall   │        │
│  │  • Feature importance  │   │  • F1-Score, AUC-ROC   │        │
│  │  • Error analysis      │   │  • Confusion Matrix    │        │
│  └────────────────────────┘   └────────────────────────┘        │
│                                                                   │
└────────────────────────────┬──────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                         DEPLOYMENT                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │                     REST API (FastAPI)                     │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │                                                            │ │
│  │  POST /predict-score                                      │ │
│  │  ├─ Input: Farmer data                                    │ │
│  │  └─ Output: Krishi Score (0-900)                          │ │
│  │                                                            │ │
│  │  POST /check-eligibility                                  │ │
│  │  ├─ Input: Farmer data                                    │ │
│  │  └─ Output: {eligible: bool, score: int, reason: str}    │ │
│  │                                                            │ │
│  │  POST /batch-predict                                      │ │
│  │  ├─ Input: List of farmer data                            │ │
│  │  └─ Output: List of predictions                           │ │
│  │                                                            │ │
│  └────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│                            ▼                                      │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │                  MONITORING & LOGGING                      │ │
│  │  • Prediction logs                                         │ │
│  │  • Model drift detection                                   │ │
│  │  • Performance metrics                                     │ │
│  │  • A/B testing results                                     │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

## Detailed Training Flow

```
START
  │
  ├─► Load Raw Data
  │     │
  │     ├─► Validate data types
  │     ├─► Check for nulls
  │     └─► Remove duplicates
  │           │
  ├─► Feature Engineering
  │     │
  │     ├─► Calculate financial ratios
  │     ├─► Calculate agricultural metrics
  │     ├─► Create risk indicators
  │     └─► Generate time-based features
  │           │
  ├─► Preprocessing
  │     │
  │     ├─► Handle missing values (imputation)
  │     ├─► Encode categorical variables
  │     ├─► Scale numerical features
  │     └─► Remove outliers
  │           │
  ├─► Split Data (Train/Validation/Test)
  │     │     70%  /    15%   /  15%
  │     │
  ├─► KRISHI SCORE MODEL TRAINING
  │     │
  │     ├─► Train LightGBM
  │     │     ├─► Hyperparameter tuning (Optuna)
  │     │     ├─► Cross-validation (5-fold)
  │     │     ├─► Evaluate on validation
  │     │     └─► Save best model
  │     │
  │     ├─► Train XGBoost
  │     │     ├─► Hyperparameter tuning (Optuna)
  │     │     ├─► Cross-validation (5-fold)
  │     │     ├─► Evaluate on validation
  │     │     └─► Save best model
  │     │
  │     ├─► Ensemble Models
  │     │     ├─► Weighted average (0.5 LGBM + 0.5 XGB)
  │     │     ├─► Stacking meta-learner
  │     │     └─► Select best approach
  │     │
  │     └─► Generate Krishi Scores
  │           │
  ├─► ELIGIBILITY MODEL TRAINING
  │     │
  │     ├─► Prepare features (Score + Business metrics)
  │     │
  │     ├─► Handle class imbalance (SMOTE if needed)
  │     │
  │     ├─► Train LightGBM Classifier
  │     │     ├─► Hyperparameter tuning
  │     │     ├─► Optimize for recall
  │     │     └─► Save model
  │     │
  │     ├─► Train XGBoost Classifier
  │     │     ├─► Hyperparameter tuning
  │     │     ├─► Optimize for recall
  │     │     └─► Save model
  │     │
  │     └─► Voting/Best model selection
  │           │
  ├─► Final Evaluation
  │     │
  │     ├─► Test set performance
  │     ├─► Feature importance analysis
  │     ├─► Error analysis
  │     └─► Generate evaluation report
  │           │
  └─► Save Models & Pipelines
        ├─► krishi_score_model.pkl
        ├─► eligibility_model.pkl
        ├─► preprocessor.pkl
        └─► model_metadata.json
          │
        END
```

## Prediction Flow (Production)

```
User Request
     │
     ▼
Receive Farmer Data (JSON)
     │
     ├─► Validate input schema
     ├─► Check required fields
     └─► Sanitize data
           │
           ▼
     Load Preprocessor
           │
           ├─► Handle missing values
           ├─► Engineer features
           ├─► Encode categorical
           └─► Scale numerical
                 │
                 ▼
     Load Krishi Score Model
                 │
                 ├─► LightGBM prediction
                 ├─► XGBoost prediction
                 └─► Ensemble prediction
                       │
                       ▼
            Krishi Score (0-900)
                       │
                       ▼
     Load Eligibility Model
                       │
                       ├─► Prepare features
                       ├─► Model prediction
                       └─► Apply business rules
                             │
                             ▼
                  Eligibility Decision
                    (YES/NO + Reason)
                             │
                             ▼
                    Log Prediction
                             │
                             ▼
                  Return Response (JSON)
                  {
                    "krishi_score": 725,
                    "score_category": "Good",
                    "eligible": true,
                    "confidence": 0.87,
                    "reason": "Eligible for loan",
                    "recommendations": [...]
                  }
```
