"""
Complete Training Pipeline for Krishi Score System
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.models.krishi_score_model import KrishiScoreModel
from src.models.eligibility_model import EligibilityModel
from src.data.feature_engineering import FeatureEngineer, handle_missing_values
from src.utils.config import SCORE_MIN, SCORE_MAX

print("="*70)
print(" " * 15 + "KRISHI SCORE TRAINING PIPELINE")
print("="*70)


def generate_sample_data(n_samples=1000):
    """
    Generate sample farmer data for demonstration
    In production, replace this with actual data loading
    """
    print("\n📊 Generating sample data...")

    np.random.seed(42)

    # Create realistic farmer data
    data = {
        # Demographics
        'age': np.random.randint(25, 70, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'education_level': np.random.choice(['Primary', 'High School', 'Graduate'], n_samples),
        'farming_experience_years': np.random.randint(2, 40, n_samples),
        'family_size': np.random.randint(2, 8, n_samples),

        # Land & Assets
        'total_land_area': np.random.uniform(0.5, 20, n_samples),
        'irrigated_land_area': np.random.uniform(0, 15, n_samples),
        'land_ownership': np.random.choice(['Owned', 'Leased', 'Shared'], n_samples),
        'equipment_count': np.random.randint(0, 5, n_samples),

        # Financial
        'annual_income': np.random.uniform(50000, 1000000, n_samples),
        'annual_expenses': np.random.uniform(30000, 700000, n_samples),
        'monthly_income': np.random.uniform(4000, 80000, n_samples),
        'monthly_loan_payment': np.random.uniform(0, 15000, n_samples),
        'total_debt': np.random.uniform(0, 500000, n_samples),
        'outstanding_debt': np.random.uniform(0, 300000, n_samples),
        'total_credit_limit': np.random.uniform(50000, 500000, n_samples),

        # Agricultural
        'actual_yield': np.random.uniform(15, 40, n_samples),
        'expected_yield': np.random.uniform(20, 35, n_samples),
        'production_costs': np.random.uniform(40000, 400000, n_samples),
        'num_crop_types': np.random.randint(1, 5, n_samples),
        'num_seasons': np.random.randint(2, 4, n_samples),

        # Credit History
        'total_delay_days': np.random.randint(0, 200, n_samples),
        'number_of_loans': np.random.randint(0, 10, n_samples),
        'on_time_payments': np.random.randint(0, 50, n_samples),
        'total_payments': np.random.randint(1, 60, n_samples),
        'num_defaults': np.random.randint(0, 3, n_samples),

        # Sustainability
        'insured_area': np.random.uniform(0, 15, n_samples),
        'uses_mobile_app': np.random.choice([True, False], n_samples),
        'uses_weather_forecast': np.random.choice([True, False], n_samples),
        'uses_market_info': np.random.choice([True, False], n_samples),
        'uses_soil_testing': np.random.choice([True, False], n_samples),
        'uses_drip_irrigation': np.random.choice([True, False], n_samples),

        # Other
        'has_bank_account': np.random.choice([True, False], n_samples, p=[0.9, 0.1]),
        'recent_default': np.random.choice([True, False], n_samples, p=[0.15, 0.85])
    }

    df = pd.DataFrame(data)

    # Fix irrigation to be <= total land
    df['irrigated_land_area'] = df[['irrigated_land_area', 'total_land_area']].min(axis=1)

    # Fix insured area
    df['insured_area'] = df[['insured_area', 'total_land_area']].min(axis=1)

    # Synthetic Krishi Score (based on multiple factors)
    # This simulates what the model should learn
    score_components = (
        0.3 * (df['on_time_payments'] / df['total_payments']).clip(0, 1) +
        0.2 * (1 - (df['total_debt'] / df['annual_income']).clip(0, 1)) +
        0.2 * (df['actual_yield'] / df['expected_yield']).clip(0, 1) +
        0.15 * (df['insured_area'] / df['total_land_area']).clip(0, 1) +
        0.15 * (df[['uses_mobile_app', 'uses_weather_forecast', 'uses_market_info']].sum(axis=1) / 3)
    )

    # Scale to 0-900
    df['krishi_score'] = (score_components * 900).clip(SCORE_MIN, SCORE_MAX)

    # Add some noise
    df['krishi_score'] = df['krishi_score'] + np.random.normal(0, 50, n_samples)
    df['krishi_score'] = df['krishi_score'].clip(SCORE_MIN, SCORE_MAX)

    # Generate eligibility (based on business rules + score)
    df['eligible'] = (
        (df['krishi_score'] >= 500) &
        (df['total_debt'] / df['annual_income'] < 0.5) &
        (~df['recent_default']) &
        (df['total_land_area'] >= 0.5) &
        (df['has_bank_account'])
    ).astype(int)

    print(f"✓ Generated {n_samples} farmer records")
    print(f"  - Eligible farmers: {df['eligible'].sum()} ({df['eligible'].mean()*100:.1f}%)")
    print(f"  - Average Krishi Score: {df['krishi_score'].mean():.1f}")

    return df


def main():
    """Main training pipeline"""

    # 1. Generate/Load Data
    df = generate_sample_data(n_samples=2000)

    # Handle missing values
    df = handle_missing_values(df)

    # 2. Prepare data for Krishi Score Model
    print("\n" + "="*70)
    print("STEP 1: TRAINING KRISHI SCORE MODEL")
    print("="*70)

    feature_cols = [col for col in df.columns if col not in ['krishi_score', 'eligible']]
    X = df[feature_cols]
    y_score = df['krishi_score']

    # Split data
    X_train, X_temp, y_train_score, y_temp_score = train_test_split(
        X, y_score, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val_score, y_test_score = train_test_split(
        X_temp, y_temp_score, test_size=0.5, random_state=42
    )

    print(f"\n📦 Data split:")
    print(f"  - Training:   {len(X_train)} samples")
    print(f"  - Validation: {len(X_val)} samples")
    print(f"  - Test:       {len(X_test)} samples")

    # Feature Engineering
    print("\n🔧 Applying feature engineering...")
    feature_engineer = FeatureEngineer()
    X_train_features = feature_engineer.fit_transform(X_train)
    X_val_features = feature_engineer.transform(X_val)
    X_test_features = feature_engineer.transform(X_test)

    print(f"✓ Features engineered: {X_train_features.shape[1]} features")

    # Train Krishi Score Model
    print("\n🚀 Training Krishi Score models...")
    score_model = KrishiScoreModel(ensemble_method='weighted_average')
    score_model.train(X_train_features, y_train_score, X_val_features, y_val_score)

    # Evaluate
    print("\n📊 Evaluating Krishi Score model on test set...")
    score_metrics = score_model.evaluate(X_test_features, y_test_score)

    # Feature importance
    print("\n🔍 Top 10 Important Features for Krishi Score:")
    importance = score_model.get_feature_importance(feature_names=X_train_features.columns)
    print(importance.head(10).to_string(index=False))

    # 3. Prepare data for Eligibility Model
    print("\n" + "="*70)
    print("STEP 2: TRAINING ELIGIBILITY MODEL")
    print("="*70)

    # Get predictions for all sets
    train_scores = score_model.predict(X_train_features)
    val_scores = score_model.predict(X_val_features)
    test_scores = score_model.predict(X_test_features)

    # Add scores to original data
    X_train_with_score = X_train.copy()
    X_train_with_score['krishi_score'] = train_scores

    X_val_with_score = X_val.copy()
    X_val_with_score['krishi_score'] = val_scores

    X_test_with_score = X_test.copy()
    X_test_with_score['krishi_score'] = test_scores

    # Get eligibility labels
    y_train_eligible = df.loc[X_train.index, 'eligible'].values
    y_val_eligible = df.loc[X_val.index, 'eligible'].values
    y_test_eligible = df.loc[X_test.index, 'eligible'].values

    print(f"\n📦 Eligibility class distribution:")
    print(f"  - Training:   Eligible: {y_train_eligible.sum()}, Not Eligible: {len(y_train_eligible) - y_train_eligible.sum()}")
    print(f"  - Validation: Eligible: {y_val_eligible.sum()}, Not Eligible: {len(y_val_eligible) - y_val_eligible.sum()}")
    print(f"  - Test:       Eligible: {y_test_eligible.sum()}, Not Eligible: {len(y_test_eligible) - y_test_eligible.sum()}")

    # Feature engineering
    X_train_elig_features = feature_engineer.transform(X_train_with_score)
    X_val_elig_features = feature_engineer.transform(X_val_with_score)
    X_test_elig_features = feature_engineer.transform(X_test_with_score)

    # Train Eligibility Model
    print("\n🚀 Training Eligibility models...")
    eligibility_model = EligibilityModel(use_voting=True)
    eligibility_model.train(
        X_train_elig_features, y_train_eligible,
        X_val_elig_features, y_val_eligible,
        handle_imbalance=True
    )

    # Evaluate
    print("\n📊 Evaluating Eligibility model on test set...")
    eligibility_results = eligibility_model.evaluate(X_test_elig_features, y_test_eligible)

    # Feature importance
    print("\n🔍 Top 10 Important Features for Eligibility:")
    elig_importance = eligibility_model.get_feature_importance(feature_names=X_train_elig_features.columns)
    print(elig_importance.head(10).to_string(index=False))

    # 4. Save Models
    print("\n" + "="*70)
    print("STEP 3: SAVING MODELS")
    print("="*70)

    model_dir = Path('models')
    model_dir.mkdir(exist_ok=True)

    joblib.dump(score_model, model_dir / 'krishi_score_model.pkl')
    joblib.dump(eligibility_model, model_dir / 'eligibility_model.pkl')
    joblib.dump(feature_engineer, model_dir / 'feature_engineer.pkl')

    print(f"\n✓ Models saved to {model_dir}/")
    print("  - krishi_score_model.pkl")
    print("  - eligibility_model.pkl")
    print("  - feature_engineer.pkl")

    # 5. Demo Predictions
    print("\n" + "="*70)
    print("STEP 4: DEMO PREDICTIONS")
    print("="*70)

    # Test on a few random samples
    test_samples = X_test.sample(3)

    for idx, (index, sample) in enumerate(test_samples.iterrows(), 1):
        print(f"\n--- Sample Farmer {idx} ---")
        print(f"Age: {sample['age']}, Land: {sample['total_land_area']:.2f} acres")
        print(f"Annual Income: ₹{sample['annual_income']:.0f}, Total Debt: ₹{sample['total_debt']:.0f}")

        # Feature engineering
        sample_df = pd.DataFrame([sample])
        sample_features = feature_engineer.transform(sample_df)

        # Predict score
        predicted_score = score_model.predict(sample_features)[0]
        actual_score = df.loc[index, 'krishi_score']
        category = score_model.get_score_category(predicted_score)

        print(f"\n🎯 Krishi Score: {predicted_score:.1f} ({category})")
        print(f"   Actual Score: {actual_score:.1f} (Error: {abs(predicted_score - actual_score):.1f})")

        # Predict eligibility
        sample_with_score = sample.copy()
        sample_with_score['krishi_score'] = predicted_score
        sample_with_score_df = pd.DataFrame([sample_with_score])
        sample_with_score_features = feature_engineer.transform(sample_with_score_df)

        eligible_pred = eligibility_model.predict(sample_with_score_features)[0]
        eligible_proba = eligibility_model.predict_proba(sample_with_score_features)[0][1]
        actual_eligible = df.loc[index, 'eligible']

        print(f"\n💼 Eligibility: {'✓ Eligible' if eligible_pred else '✗ Not Eligible'}")
        print(f"   Confidence: {eligible_proba:.1%}")
        print(f"   Actual: {'Eligible' if actual_eligible else 'Not Eligible'}")

    # Final summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\n✅ Models are ready for deployment!")
    print("\n📌 Next steps:")
    print("  1. Start the API: python api/app.py")
    print("  2. Test predictions using the API endpoints")
    print("  3. Monitor model performance and retrain as needed")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
