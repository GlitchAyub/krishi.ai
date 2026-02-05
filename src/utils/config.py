"""
Configuration file for Krishi Score System
"""

# Model parameters
SCORE_MIN = 0
SCORE_MAX = 900

# Score categories
SCORE_CATEGORIES = {
    (0, 300): "Very Poor",
    (301, 500): "Poor",
    (501, 650): "Fair",
    (651, 750): "Good",
    (751, 850): "Very Good",
    (851, 900): "Excellent"
}

# Eligibility thresholds
ELIGIBILITY_CONFIG = {
    'min_krishi_score': 500,
    'max_debt_to_income_ratio': 0.5,
    'min_land_area': 0.5,  # in acres
    'require_bank_account': True,
    'allow_recent_default': False
}

# Feature weights for score calculation
SCORE_WEIGHTS = {
    'credit_history': 0.35,
    'financial_performance': 0.25,
    'agricultural_performance': 0.20,
    'sustainability': 0.10,
    'market_engagement': 0.10
}

# LightGBM default parameters
LGBM_SCORE_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 50,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'max_depth': 10,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1
}

LGBM_ELIGIBILITY_PARAMS = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'max_depth': 8,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1,
    'is_unbalance': True
}

# XGBoost default parameters
XGB_SCORE_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'min_child_weight': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'tree_method': 'hist'
}

XGB_ELIGIBILITY_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'max_depth': 5,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'min_child_weight': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'tree_method': 'hist',
    'scale_pos_weight': 1
}

# Ensemble configuration
ENSEMBLE_CONFIG = {
    'method': 'weighted_average',  # Options: 'weighted_average', 'stacking', 'best_model'
    'lgbm_weight': 0.5,
    'xgb_weight': 0.5
}

# Cross-validation settings
CV_CONFIG = {
    'n_splits': 5,
    'shuffle': True,
    'random_state': 42
}

# Feature groups
FEATURE_GROUPS = {
    'demographic': ['age', 'gender', 'education_level', 'farming_experience_years', 'family_size'],
    'land_assets': ['total_land_area', 'irrigated_land_ratio', 'land_ownership', 'equipment_count'],
    'financial': ['annual_income', 'debt_to_income_ratio', 'savings_rate', 'loan_burden'],
    'credit': ['repayment_consistency', 'avg_delay_days', 'credit_utilization', 'years_since_last_default'],
    'agricultural': ['yield_efficiency', 'income_per_acre', 'profit_margin', 'crop_diversification_score'],
    'sustainability': ['insurance_coverage_ratio', 'technology_adoption_score', 'govt_scheme_participation']
}

# Data validation rules
VALIDATION_RULES = {
    'age': {'min': 18, 'max': 100},
    'farming_experience_years': {'min': 0, 'max': 80},
    'total_land_area': {'min': 0, 'max': 10000},
    'annual_income': {'min': 0, 'max': 100000000},
    'debt_to_income_ratio': {'min': 0, 'max': 10}
}

# Paths
MODEL_DIR = 'models'
DATA_DIR = 'data'
LOG_DIR = 'logs'
