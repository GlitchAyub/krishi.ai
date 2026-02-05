"""
Krishi Score Prediction Model
Uses LightGBM and XGBoost ensemble for regression
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna
from optuna.samplers import TPESampler
import warnings
warnings.filterwarnings('ignore')

from ..utils.config import (
    LGBM_SCORE_PARAMS, XGB_SCORE_PARAMS,
    ENSEMBLE_CONFIG, CV_CONFIG, SCORE_MIN, SCORE_MAX
)


class KrishiScoreModel:
    """
    Ensemble model for predicting Krishi Score (0-900)
    Combines LightGBM and XGBoost
    """

    def __init__(self, lgbm_params=None, xgb_params=None, ensemble_method='weighted_average'):
        self.lgbm_params = lgbm_params or LGBM_SCORE_PARAMS
        self.xgb_params = xgb_params or XGB_SCORE_PARAMS
        self.ensemble_method = ensemble_method

        self.lgbm_model = None
        self.xgb_model = None
        self.meta_model = None

        self.lgbm_weight = ENSEMBLE_CONFIG['lgbm_weight']
        self.xgb_weight = ENSEMBLE_CONFIG['xgb_weight']

        self.is_fitted = False

    def _clip_scores(self, scores):
        """Clip scores to valid range [0, 900]"""
        return np.clip(scores, SCORE_MIN, SCORE_MAX)

    def train_lgbm(self, X_train, y_train, X_val=None, y_val=None):
        """Train LightGBM model"""
        print("Training LightGBM model...")

        self.lgbm_model = LGBMRegressor(**self.lgbm_params)

        if X_val is not None and y_val is not None:
            self.lgbm_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric='rmse',
                callbacks=[
                    # early_stopping(stopping_rounds=50, verbose=False)
                ]
            )
        else:
            self.lgbm_model.fit(X_train, y_train)

        # Predictions
        train_pred = self.lgbm_model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_mae = mean_absolute_error(y_train, train_pred)
        train_r2 = r2_score(y_train, train_pred)

        print(f"LightGBM - Train RMSE: {train_rmse:.2f}, MAE: {train_mae:.2f}, R²: {train_r2:.4f}")

        if X_val is not None:
            val_pred = self.lgbm_model.predict(X_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            val_mae = mean_absolute_error(y_val, val_pred)
            val_r2 = r2_score(y_val, val_pred)
            print(f"LightGBM - Val RMSE: {val_rmse:.2f}, MAE: {val_mae:.2f}, R²: {val_r2:.4f}")

        return self.lgbm_model

    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model"""
        print("\nTraining XGBoost model...")

        self.xgb_model = XGBRegressor(**self.xgb_params)

        if X_val is not None and y_val is not None:
            self.xgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.xgb_model.fit(X_train, y_train)

        # Predictions
        train_pred = self.xgb_model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_mae = mean_absolute_error(y_train, train_pred)
        train_r2 = r2_score(y_train, train_pred)

        print(f"XGBoost - Train RMSE: {train_rmse:.2f}, MAE: {train_mae:.2f}, R²: {train_r2:.4f}")

        if X_val is not None:
            val_pred = self.xgb_model.predict(X_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            val_mae = mean_absolute_error(y_val, val_pred)
            val_r2 = r2_score(y_val, val_pred)
            print(f"XGBoost - Val RMSE: {val_rmse:.2f}, MAE: {val_mae:.2f}, R²: {val_r2:.4f}")

        return self.xgb_model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train both models"""
        self.train_lgbm(X_train, y_train, X_val, y_val)
        self.train_xgboost(X_train, y_train, X_val, y_val)

        self.is_fitted = True

        print("\n" + "="*60)
        print("Both models trained successfully!")
        print("="*60)

    def predict_lgbm(self, X):
        """Get LightGBM predictions"""
        if self.lgbm_model is None:
            raise ValueError("LightGBM model not trained yet")
        return self._clip_scores(self.lgbm_model.predict(X))

    def predict_xgboost(self, X):
        """Get XGBoost predictions"""
        if self.xgb_model is None:
            raise ValueError("XGBoost model not trained yet")
        return self._clip_scores(self.xgb_model.predict(X))

    def predict(self, X):
        """
        Get ensemble predictions
        Methods: 'weighted_average', 'best_model', 'stacking'
        """
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        if self.ensemble_method == 'weighted_average':
            lgbm_pred = self.predict_lgbm(X)
            xgb_pred = self.predict_xgboost(X)
            ensemble_pred = self.lgbm_weight * lgbm_pred + self.xgb_weight * xgb_pred
            return self._clip_scores(ensemble_pred)

        elif self.ensemble_method == 'best_model':
            # Use the model with better validation performance
            # For now, default to LightGBM
            return self.predict_lgbm(X)

        elif self.ensemble_method == 'stacking':
            # TODO: Implement stacking with meta-learner
            raise NotImplementedError("Stacking not implemented yet")

        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        if not self.is_fitted:
            raise ValueError("Models not trained yet")

        # Individual model predictions
        lgbm_pred = self.predict_lgbm(X_test)
        xgb_pred = self.predict_xgboost(X_test)
        ensemble_pred = self.predict(X_test)

        # Metrics
        metrics = {
            'lgbm': {
                'rmse': np.sqrt(mean_squared_error(y_test, lgbm_pred)),
                'mae': mean_absolute_error(y_test, lgbm_pred),
                'r2': r2_score(y_test, lgbm_pred)
            },
            'xgboost': {
                'rmse': np.sqrt(mean_squared_error(y_test, xgb_pred)),
                'mae': mean_absolute_error(y_test, xgb_pred),
                'r2': r2_score(y_test, xgb_pred)
            },
            'ensemble': {
                'rmse': np.sqrt(mean_squared_error(y_test, ensemble_pred)),
                'mae': mean_absolute_error(y_test, ensemble_pred),
                'r2': r2_score(y_test, ensemble_pred)
            }
        }

        # Print results
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        for model_name, model_metrics in metrics.items():
            print(f"\n{model_name.upper()}:")
            print(f"  RMSE: {model_metrics['rmse']:.2f}")
            print(f"  MAE:  {model_metrics['mae']:.2f}")
            print(f"  R²:   {model_metrics['r2']:.4f}")
        print("="*60)

        return metrics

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
        """Perform cross-validation"""
        print(f"\nPerforming {cv}-fold cross-validation...")

        kf = KFold(n_splits=cv, shuffle=True, random_state=42)

        # LightGBM CV
        lgbm_scores = cross_val_score(
            LGBMRegressor(**self.lgbm_params),
            X, y, cv=kf, scoring='neg_root_mean_squared_error'
        )

        # XGBoost CV
        xgb_scores = cross_val_score(
            XGBRegressor(**self.xgb_params),
            X, y, cv=kf, scoring='neg_root_mean_squared_error'
        )

        print(f"\nLightGBM CV RMSE: {-lgbm_scores.mean():.2f} (+/- {lgbm_scores.std():.2f})")
        print(f"XGBoost CV RMSE:  {-xgb_scores.mean():.2f} (+/- {xgb_scores.std():.2f})")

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
                    'objective': 'regression',
                    'metric': 'rmse',
                    'boosting_type': 'gbdt',
                    'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 15),
                    'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0),
                    'random_state': 42,
                    'verbose': -1
                }
                model = LGBMRegressor(**params)

            else:  # xgb
                params = {
                    'objective': 'reg:squarederror',
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'gamma': trial.suggest_float('gamma', 0, 0.5),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 2.0),
                    'random_state': 42,
                    'tree_method': 'hist'
                }
                model = XGBRegressor(**params)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))

            return rmse

        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        print(f"\nBest {model_type.upper()} parameters:")
        print(study.best_params)
        print(f"Best RMSE: {study.best_value:.2f}")

        return study.best_params

    def get_score_category(self, score):
        """Get category for a given score"""
        from ..utils.config import SCORE_CATEGORIES

        for (min_score, max_score), category in SCORE_CATEGORIES.items():
            if min_score <= score <= max_score:
                return category
        return "Unknown"
