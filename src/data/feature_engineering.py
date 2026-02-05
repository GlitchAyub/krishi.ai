"""
Feature Engineering for Krishi Score System
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering pipeline for Krishi Score"""

    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.fitted = False

    def create_financial_features(self, df):
        """Create financial ratio features"""
        df = df.copy()

        # Debt ratios
        df['debt_to_income_ratio'] = df['total_debt'] / (df['annual_income'] + 1)
        df['debt_to_income_ratio'] = df['debt_to_income_ratio'].clip(0, 10)

        # Savings rate
        df['savings_rate'] = (df['annual_income'] - df['annual_expenses']) / (df['annual_income'] + 1)
        df['savings_rate'] = df['savings_rate'].clip(-1, 1)

        # Loan burden
        df['loan_burden'] = df['monthly_loan_payment'] / (df['monthly_income'] + 1)
        df['loan_burden'] = df['loan_burden'].clip(0, 1)

        # Credit utilization
        df['credit_utilization'] = df['outstanding_debt'] / (df['total_credit_limit'] + 1)
        df['credit_utilization'] = df['credit_utilization'].clip(0, 1)

        return df

    def create_agricultural_features(self, df):
        """Create agricultural performance features"""
        df = df.copy()

        # Yield efficiency (actual vs expected)
        df['yield_efficiency'] = df['actual_yield'] / (df['expected_yield'] + 1)
        df['yield_efficiency'] = df['yield_efficiency'].clip(0, 3)

        # Income per acre
        df['income_per_acre'] = df['annual_income'] / (df['total_land_area'] + 0.1)

        # Profit margin
        df['profit_margin'] = (df['annual_income'] - df['production_costs']) / (df['annual_income'] + 1)
        df['profit_margin'] = df['profit_margin'].clip(-1, 1)

        # Land utilization
        df['irrigated_land_ratio'] = df['irrigated_land_area'] / (df['total_land_area'] + 0.1)
        df['irrigated_land_ratio'] = df['irrigated_land_ratio'].clip(0, 1)

        # Crop diversification (number of different crops / seasons)
        if 'num_crop_types' in df.columns and 'num_seasons' in df.columns:
            df['crop_diversification_score'] = df['num_crop_types'] / (df['num_seasons'] + 1)

        return df

    def create_credit_features(self, df):
        """Create credit behavior features"""
        df = df.copy()

        # Average delay in loan repayment
        if 'total_delay_days' in df.columns and 'number_of_loans' in df.columns:
            df['avg_delay_days'] = df['total_delay_days'] / (df['number_of_loans'] + 1)

        # Repayment consistency
        if 'on_time_payments' in df.columns and 'total_payments' in df.columns:
            df['repayment_consistency'] = df['on_time_payments'] / (df['total_payments'] + 1)
            df['repayment_consistency'] = df['repayment_consistency'].clip(0, 1)

        # Years since last default
        if 'last_default_date' in df.columns:
            df['years_since_last_default'] = (pd.Timestamp.now() - pd.to_datetime(df['last_default_date'])).dt.days / 365.25
            df['years_since_last_default'] = df['years_since_last_default'].fillna(999)

        # Default flag
        if 'num_defaults' in df.columns:
            df['has_default'] = (df['num_defaults'] > 0).astype(int)

        return df

    def create_sustainability_features(self, df):
        """Create sustainability and modern practice features"""
        df = df.copy()

        # Insurance coverage ratio
        if 'insured_area' in df.columns:
            df['insurance_coverage_ratio'] = df['insured_area'] / (df['total_land_area'] + 0.1)
            df['insurance_coverage_ratio'] = df['insurance_coverage_ratio'].clip(0, 1)

        # Technology adoption score (count of digital tools used)
        tech_columns = ['uses_mobile_app', 'uses_weather_forecast', 'uses_market_info',
                       'uses_soil_testing', 'uses_drip_irrigation']
        available_tech_cols = [col for col in tech_columns if col in df.columns]
        if available_tech_cols:
            df['technology_adoption_score'] = df[available_tech_cols].sum(axis=1) / len(available_tech_cols)

        # Government scheme participation
        scheme_columns = ['pmkisan_beneficiary', 'fasal_bima_enrolled', 'kcc_holder']
        available_scheme_cols = [col for col in scheme_columns if col in df.columns]
        if available_scheme_cols:
            df['govt_scheme_participation'] = df[available_scheme_cols].sum(axis=1) / len(available_scheme_cols)

        return df

    def create_time_features(self, df):
        """Create time-based features"""
        df = df.copy()

        # Farming experience
        if 'farming_start_year' in df.columns:
            df['farming_experience_years'] = pd.Timestamp.now().year - df['farming_start_year']
            df['farming_experience_years'] = df['farming_experience_years'].clip(0, 80)

        # Account age (for banking behavior)
        if 'account_opening_date' in df.columns:
            df['account_age_years'] = (pd.Timestamp.now() - pd.to_datetime(df['account_opening_date'])).dt.days / 365.25

        return df

    def create_interaction_features(self, df):
        """Create interaction features"""
        df = df.copy()

        # Land quality * land area
        if 'soil_quality_rating' in df.columns:
            df['effective_land_quality'] = df['soil_quality_rating'] * df['total_land_area']

        # Income stability (income * repayment consistency)
        if 'repayment_consistency' in df.columns:
            df['income_stability'] = df['annual_income'] * df['repayment_consistency']

        # Risk score (debt ratio * default history)
        if 'debt_to_income_ratio' in df.columns and 'has_default' in df.columns:
            df['financial_risk_score'] = df['debt_to_income_ratio'] * (1 + df['has_default'])

        return df

    def encode_categorical_features(self, df, fit=True):
        """Encode categorical variables"""
        df = df.copy()

        # List of categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.encoders[col] = LabelEncoder()
                    df[col] = self.encoders[col].fit_transform(df[col].astype(str))
                else:
                    if col in self.encoders:
                        # Handle unseen categories
                        df[col] = df[col].astype(str).map(
                            lambda x: x if x in self.encoders[col].classes_ else 'unknown'
                        )
                        if 'unknown' not in self.encoders[col].classes_:
                            self.encoders[col].classes_ = np.append(self.encoders[col].classes_, 'unknown')
                        df[col] = self.encoders[col].transform(df[col])

        return df

    def scale_features(self, df, fit=True):
        """Scale numerical features"""
        df = df.copy()

        # Columns to scale
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Separate ratio features (already 0-1) from others
        ratio_features = [col for col in numerical_cols if 'ratio' in col or 'rate' in col
                         or 'consistency' in col or 'coverage' in col]
        other_features = [col for col in numerical_cols if col not in ratio_features]

        # Standard scaling for non-ratio features
        if other_features:
            if fit:
                self.scalers['standard'] = StandardScaler()
                df[other_features] = self.scalers['standard'].fit_transform(df[other_features])
            else:
                if 'standard' in self.scalers:
                    df[other_features] = self.scalers['standard'].transform(df[other_features])

        # MinMax scaling for ratio features (if needed)
        if ratio_features:
            if fit:
                self.scalers['minmax'] = MinMaxScaler()
                df[ratio_features] = self.scalers['minmax'].fit_transform(df[ratio_features])
            else:
                if 'minmax' in self.scalers:
                    df[ratio_features] = self.scalers['minmax'].transform(df[ratio_features])

        return df

    def fit_transform(self, df):
        """Fit and transform features"""
        df = df.copy()

        # Create all features
        df = self.create_financial_features(df)
        df = self.create_agricultural_features(df)
        df = self.create_credit_features(df)
        df = self.create_sustainability_features(df)
        df = self.create_time_features(df)
        df = self.create_interaction_features(df)

        # Encode categorical
        df = self.encode_categorical_features(df, fit=True)

        # Scale numerical
        df = self.scale_features(df, fit=True)

        self.fitted = True
        return df

    def transform(self, df):
        """Transform features using fitted transformers"""
        if not self.fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")

        df = df.copy()

        # Create all features
        df = self.create_financial_features(df)
        df = self.create_agricultural_features(df)
        df = self.create_credit_features(df)
        df = self.create_sustainability_features(df)
        df = self.create_time_features(df)
        df = self.create_interaction_features(df)

        # Encode categorical
        df = self.encode_categorical_features(df, fit=False)

        # Scale numerical
        df = self.scale_features(df, fit=False)

        return df


def handle_missing_values(df, strategy='mean'):
    """Handle missing values in dataframe"""
    df = df.copy()

    numerical_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    # Handle numerical columns
    if strategy == 'mean':
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
    elif strategy == 'median':
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
    elif strategy == 'zero':
        df[numerical_cols] = df[numerical_cols].fillna(0)

    # Handle categorical columns
    df[categorical_cols] = df[categorical_cols].fillna('unknown')

    return df


def remove_outliers(df, columns=None, method='iqr', threshold=3):
    """Remove outliers from dataframe"""
    df = df.copy()

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns

    if method == 'iqr':
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

    elif method == 'zscore':
        for col in columns:
            if col in df.columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]

    return df
