"""
Eligibility Classification Model
Uses LightGBM and XGBoost for binary classification
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import VotingClassifier
from imblearn.over_sampling import SMOTE
import optuna
from optuna.samplers import TPESampler
import warnings
warnings.filterwarnings('ignore')

from ..utils.config import (
    LGBM_ELIGIBILITY_PARAMS, XGB_ELIGIBILITY_PARAMS,
    ELIGIBILITY_CONFIG, CV_CONFIG
)


class EligibilityModel:
    """
    Binary classification model for farmer loan eligibility
    Combines LightGBM and XGBoost with business rules
    """

    def __init__(self, lgbm_params=None, xgb_params=None, use_voting=True):
        self.lgbm_params = lgbm_params or LGBM_ELIGIBILITY_PARAMS
        self.xgb_params = xgb_params or XGB_ELIGIBILITY_PARAMS
        self.use_voting = use_voting

        self.lgbm_model = None
        self.xgb_model = None
        self.voting_model = None

        self.is_fitted = False

    def handle_class_imbalance(self, X_train, y_train, method='smote'):
        """Handle class imbalance in training data"""
        if method == 'smote':
            print("Applying SMOTE for class imbalance...")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

            print(f"Original class distribution: {np.bincount(y_train)}")
            print(f"Resampled class distribution: {np.bincount(y_resampled)}")

            return X_resampled, y_resampled

        return X_train, y_train

    def train_lgbm(self, X_train, y_train, X_val=None, y_val=None):
        """Train LightGBM classifier"""
        print("Training LightGBM classifier...")

        self.lgbm_model = LGBMClassifier(**self.lgbm_params)

        if X_val is not None and y_val is not None:
            self.lgbm_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric='auc'
            )
        else:
            self.lgbm_model.fit(X_train, y_train)

        # Training metrics
        train_pred = self.lgbm_model.predict(X_train)
        train_proba = self.lgbm_model.predict_proba(X_train)[:, 1]

        print(f"\nLightGBM - Training Metrics:")
        print(f"  Accuracy:  {accuracy_score(y_train, train_pred):.4f}")
        print(f"  Precision: {precision_score(y_train, train_pred):.4f}")
        print(f"  Recall:    {recall_score(y_train, train_pred):.4f}")
        print(f"  F1-Score:  {f1_score(y_train, train_pred):.4f}")
        print(f"  AUC-ROC:   {roc_auc_score(y_train, train_proba):.4f}")

        if X_val is not None:
            val_pred = self.lgbm_model.predict(X_val)
            val_proba = self.lgbm_model.predict_proba(X_val)[:, 1]

            print(f"\nLightGBM - Validation Metrics:")
            print(f"  Accuracy:  {accuracy_score(y_val, val_pred):.4f}")
            print(f"  Precision: {precision_score(y_val, val_pred):.4f}")
            print(f"  Recall:    {recall_score(y_val, val_pred):.4f}")
            print(f"  F1-Score:  {f1_score(y_val, val_pred):.4f}")
            print(f"  AUC-ROC:   {roc_auc_score(y_val, val_proba):.4f}")

        return self.lgbm_model

    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost classifier"""
        print("\nTraining XGBoost classifier...")

        self.xgb_model = XGBClassifier(**self.xgb_params)

        if X_val is not None and y_val is not None:
            self.xgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.xgb_model.fit(X_train, y_train)

        # Training metrics
        train_pred = self.xgb_model.predict(X_train)
        train_proba = self.xgb_model.predict_proba(X_train)[:, 1]

        print(f"\nXGBoost - Training Metrics:")
        print(f"  Accuracy:  {accuracy_score(y_train, train_pred):.4f}")
        print(f"  Precision: {precision_score(y_train, train_pred):.4f}")
        print(f"  Recall:    {recall_score(y_train, train_pred):.4f}")
        print(f"  F1-Score:  {f1_score(y_train, train_pred):.4f}")
        print(f"  AUC-ROC:   {roc_auc_score(y_train, train_proba):.4f}")

        if X_val is not None:
            val_pred = self.xgb_model.predict(X_val)
            val_proba = self.xgb_model.predict_proba(X_val)[:, 1]

            print(f"\nXGBoost - Validation Metrics:")
            print(f"  Accuracy:  {accuracy_score(y_val, val_pred):.4f}")
            print(f"  Precision: {precision_score(y_val, val_pred):.4f}")
            print(f"  Recall:    {recall_score(y_val, val_pred):.4f}")
            print(f"  F1-Score:  {f1_score(y_val, val_pred):.4f}")
            print(f"  AUC-ROC:   {roc_auc_score(y_val, val_proba):.4f}")

        return self.xgb_model

    def train(self, X_train, y_train, X_val=None, y_val=None, handle_imbalance=True):
        """Train both models and create voting classifier"""

        # Handle class imbalance
        if handle_imbalance:
            X_train, y_train = self.handle_class_imbalance(X_train, y_train)

        # Train individual models
        self.train_lgbm(X_train, y_train, X_val, y_val)
        self.train_xgboost(X_train, y_train, X_val, y_val)

        # Create voting classifier
        if self.use_voting:
            print("\nCreating Voting Classifier...")
            self.voting_model = VotingClassifier(
                estimators=[
                    ('lgbm', self.lgbm_model),
                    ('xgb', self.xgb_model)
                ],
                voting='soft'  # Use probability averages
            )
            self.voting_model.fit(X_train, y_train)

        self.is_fitted = True

        print("\n" + "="*60)
        print("All models trained successfully!")
        print("="*60)

    def predict(self, X, use_business_rules=True):
        """
        Make predictions with optional business rule overlay
        """
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        # Get model predictions
        if self.use_voting and self.voting_model is not None:
            predictions = self.voting_model.predict(X)
        else:
            # Use LightGBM as default
            predictions = self.lgbm_model.predict(X)

        # Apply business rules if enabled
        if use_business_rules:
            predictions = self._apply_business_rules(X, predictions)

        return predictions

    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        if self.use_voting and self.voting_model is not None:
            return self.voting_model.predict_proba(X)
        else:
            return self.lgbm_model.predict_proba(X)

    def _apply_business_rules(self, X, predictions):
        """
        Apply business rules to override model predictions
        X should be a DataFrame with original feature values
        """
        # This is a placeholder - in production, you'd apply actual rules
        # based on specific columns in X

        # Example rules (pseudo-code):
        # if krishi_score < 500: prediction = 0
        # if debt_to_income_ratio > 0.5: prediction = 0
        # if recent_default == True: prediction = 0

        return predictions

    def check_eligibility_with_rules(self, farmer_data):
        """
        Check eligibility with explicit business rules
        farmer_data: dict or Series with farmer information
        """
        reasons = []

        # Extract features
        krishi_score = farmer_data.get('krishi_score', 0)
        debt_ratio = farmer_data.get('debt_to_income_ratio', 0)
        land_area = farmer_data.get('total_land_area', 0)
        has_bank = farmer_data.get('has_bank_account', False)
        recent_default = farmer_data.get('recent_default', False)

        # Hard rules
        if krishi_score < ELIGIBILITY_CONFIG['min_krishi_score']:
            return False, f"Krishi Score ({krishi_score}) below minimum threshold ({ELIGIBILITY_CONFIG['min_krishi_score']})"

        if debt_ratio > ELIGIBILITY_CONFIG['max_debt_to_income_ratio']:
            return False, f"Debt-to-income ratio ({debt_ratio:.2f}) too high"

        if land_area < ELIGIBILITY_CONFIG['min_land_area']:
            return False, f"Land area ({land_area} acres) below minimum requirement"

        if ELIGIBILITY_CONFIG['require_bank_account'] and not has_bank:
            return False, "No active bank account"

        if not ELIGIBILITY_CONFIG['allow_recent_default'] and recent_default:
            return False, "Recent loan default on record"

        return True, "Meets all eligibility criteria"

    def evaluate(self, X_test, y_test):
        """Comprehensive evaluation on test set"""
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        # Predictions
        lgbm_pred = self.lgbm_model.predict(X_test)
        lgbm_proba = self.lgbm_model.predict_proba(X_test)[:, 1]

        xgb_pred = self.xgb_model.predict(X_test)
        xgb_proba = self.xgb_model.predict_proba(X_test)[:, 1]

        if self.use_voting:
            voting_pred = self.voting_model.predict(X_test)
            voting_proba = self.voting_model.predict_proba(X_test)[:, 1]

        # Metrics
        print("\n" + "="*60)
        print("ELIGIBILITY MODEL EVALUATION")
        print("="*60)

        models = {
            'LightGBM': (lgbm_pred, lgbm_proba),
            'XGBoost': (xgb_pred, xgb_proba)
        }

        if self.use_voting:
            models['Voting'] = (voting_pred, voting_proba)

        results = {}

        for model_name, (pred, proba) in models.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy:  {accuracy_score(y_test, pred):.4f}")
            print(f"  Precision: {precision_score(y_test, pred, zero_division=0):.4f}")
            print(f"  Recall:    {recall_score(y_test, pred, zero_division=0):.4f}")
            print(f"  F1-Score:  {f1_score(y_test, pred, zero_division=0):.4f}")
            print(f"  AUC-ROC:   {roc_auc_score(y_test, proba):.4f}")

            print(f"\n  Confusion Matrix:")
            cm = confusion_matrix(y_test, pred)
            print(f"    TN: {cm[0,0]}, FP: {cm[0,1]}")
            print(f"    FN: {cm[1,0]}, TP: {cm[1,1]}")

            results[model_name] = {
                'accuracy': accuracy_score(y_test, pred),
                'precision': precision_score(y_test, pred, zero_division=0),
                'recall': recall_score(y_test, pred, zero_division=0),
                'f1': f1_score(y_test, pred, zero_division=0),
                'auc': roc_auc_score(y_test, proba),
                'confusion_matrix': cm
            }

        print("="*60)

        return results

    def get_feature_importance(self, feature_names=None):
        """Get feature importance from both models"""
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        importance_df = pd.DataFrame()

        if feature_names is not None:
            importance_df['feature'] = feature_names
        else:
            importance_df['feature'] = [f'feature_{i}' for i in range(len(self.lgbm_model.feature_importances_))]

        importance_df['lgbm_importance'] = self.lgbm_model.feature_importances_
        importance_df['xgb_importance'] = self.xgb_model.feature_importances_

        # Average importance
        importance_df['avg_importance'] = (
            importance_df['lgbm_importance'] + importance_df['xgb_importance']
        ) / 2

        importance_df = importance_df.sort_values('avg_importance', ascending=False)

        return importance_df

    def cross_validate(self, X, y, cv=5):
        """Perform stratified cross-validation"""
        print(f"\nPerforming {cv}-fold stratified cross-validation...")

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        # LightGBM CV
        lgbm_scores = cross_val_score(
            LGBMClassifier(**self.lgbm_params),
            X, y, cv=skf, scoring='roc_auc'
        )

        # XGBoost CV
        xgb_scores = cross_val_score(
            XGBClassifier(**self.xgb_params),
            X, y, cv=skf, scoring='roc_auc'
        )

        print(f"\nLightGBM CV AUC: {lgbm_scores.mean():.4f} (+/- {lgbm_scores.std():.4f})")
        print(f"XGBoost CV AUC:  {xgb_scores.mean():.4f} (+/- {xgb_scores.std():.4f})")

        return {
            'lgbm_cv_scores': lgbm_scores,
            'xgb_cv_scores': xgb_scores
        }

    def tune_hyperparameters(self, X_train, y_train, X_val, y_val, n_trials=50, model_type='lgbm'):
        """
        Hyperparameter tuning using Optuna
        model_type: 'lgbm' or 'xgb'
        """
        print(f"\nTuning {model_type.upper()} hyperparameters with Optuna...")

        def objective(trial):
            if model_type == 'lgbm':
                params = {
                    'objective': 'binary',
                    'metric': 'auc',
                    'boosting_type': 'gbdt',
                    'num_leaves': trial.suggest_int('num_leaves', 20, 80),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 12),
                    'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0),
                    'random_state': 42,
                    'verbose': -1,
                    'is_unbalance': True
                }
                model = LGBMClassifier(**params)

            else:  # xgb
                params = {
                    'objective': 'binary:logistic',
                    'eval_metric': 'auc',
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'gamma': trial.suggest_float('gamma', 0, 0.5),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 2.0),
                    'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1, 5),
                    'random_state': 42,
                    'tree_method': 'hist'
                }
                model = XGBClassifier(**params)

            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_proba)

            return auc

        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        print(f"\nBest {model_type.upper()} parameters:")
        print(study.best_params)
        print(f"Best AUC: {study.best_value:.4f}")

        return study.best_params
