"""
Example Usage of Krishi Score System
Demonstrates how to make predictions using trained models
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Load trained models
print("Loading models...")
model_dir = Path('models')

krishi_score_model = joblib.load(model_dir / 'krishi_score_model.pkl')
eligibility_model = joblib.load(model_dir / 'eligibility_model.pkl')
feature_engineer = joblib.load(model_dir / 'feature_engineer.pkl')

print("✓ Models loaded successfully!\n")


def predict_krishi_score(farmer_data):
    """Predict Krishi Score for a farmer"""

    # Convert to DataFrame
    farmer_df = pd.DataFrame([farmer_data])

    # Apply feature engineering
    farmer_features = feature_engineer.transform(farmer_df)

    # Get predictions from both models
    ensemble_score = krishi_score_model.predict(farmer_features)[0]
    lgbm_score = krishi_score_model.predict_lgbm(farmer_features)[0]
    xgb_score = krishi_score_model.predict_xgboost(farmer_features)[0]

    # Get category
    category = krishi_score_model.get_score_category(ensemble_score)

    return {
        'ensemble_score': ensemble_score,
        'lgbm_score': lgbm_score,
        'xgb_score': xgb_score,
        'category': category
    }


def check_eligibility(farmer_data):
    """Check eligibility for a farmer"""

    # First get Krishi score
    score_result = predict_krishi_score(farmer_data)
    krishi_score = score_result['ensemble_score']

    # Add score to farmer data
    farmer_data_with_score = farmer_data.copy()
    farmer_data_with_score['krishi_score'] = krishi_score

    # Check business rules first
    eligible_by_rules, reason = eligibility_model.check_eligibility_with_rules(farmer_data_with_score)

    if not eligible_by_rules:
        return {
            'eligible': False,
            'krishi_score': krishi_score,
            'probability': 0.0,
            'reason': reason,
            'passed_business_rules': False
        }

    # Apply ML model
    farmer_df = pd.DataFrame([farmer_data_with_score])
    farmer_features = feature_engineer.transform(farmer_df)

    prediction = eligibility_model.predict(farmer_features, use_business_rules=False)[0]
    probability = eligibility_model.predict_proba(farmer_features)[0][1]

    return {
        'eligible': bool(prediction == 1),
        'krishi_score': krishi_score,
        'probability': probability,
        'reason': "Eligible for loan" if prediction == 1 else "Not eligible based on risk assessment",
        'passed_business_rules': True
    }


# Example farmers
print("="*70)
print("EXAMPLE PREDICTIONS")
print("="*70)

# Example 1: Good farmer with high score
print("\n--- Example 1: Strong Farmer Profile ---")
farmer1 = {
    'age': 45,
    'gender': 'Male',
    'education_level': 'High School',
    'farming_experience_years': 20,
    'family_size': 5,
    'total_land_area': 8.0,
    'irrigated_land_area': 6.0,
    'land_ownership': 'Owned',
    'equipment_count': 3,
    'annual_income': 500000,
    'annual_expenses': 250000,
    'monthly_income': 40000,
    'monthly_loan_payment': 5000,
    'total_debt': 100000,
    'outstanding_debt': 50000,
    'total_credit_limit': 300000,
    'actual_yield': 35,
    'expected_yield': 30,
    'production_costs': 150000,
    'num_crop_types': 3,
    'num_seasons': 3,
    'total_delay_days': 10,
    'number_of_loans': 3,
    'on_time_payments': 28,
    'total_payments': 30,
    'num_defaults': 0,
    'insured_area': 6.0,
    'uses_mobile_app': True,
    'uses_weather_forecast': True,
    'uses_market_info': True,
    'uses_soil_testing': True,
    'uses_drip_irrigation': True,
    'has_bank_account': True,
    'recent_default': False
}

score1 = predict_krishi_score(farmer1)
print(f"\n🎯 Krishi Score: {score1['ensemble_score']:.1f} ({score1['category']})")
print(f"   - LightGBM: {score1['lgbm_score']:.1f}")
print(f"   - XGBoost:  {score1['xgb_score']:.1f}")

eligibility1 = check_eligibility(farmer1)
print(f"\n💼 Eligibility: {'✓ ELIGIBLE' if eligibility1['eligible'] else '✗ NOT ELIGIBLE'}")
print(f"   - Confidence: {eligibility1['probability']:.1%}")
print(f"   - Reason: {eligibility1['reason']}")


# Example 2: Farmer with challenges
print("\n\n--- Example 2: Farmer with Challenges ---")
farmer2 = {
    'age': 35,
    'gender': 'Male',
    'education_level': 'Primary',
    'farming_experience_years': 8,
    'family_size': 6,
    'total_land_area': 2.0,
    'irrigated_land_area': 0.5,
    'land_ownership': 'Leased',
    'equipment_count': 0,
    'annual_income': 120000,
    'annual_expenses': 100000,
    'monthly_income': 10000,
    'monthly_loan_payment': 4000,
    'total_debt': 80000,
    'outstanding_debt': 70000,
    'total_credit_limit': 100000,
    'actual_yield': 18,
    'expected_yield': 25,
    'production_costs': 60000,
    'num_crop_types': 1,
    'num_seasons': 2,
    'total_delay_days': 120,
    'number_of_loans': 2,
    'on_time_payments': 8,
    'total_payments': 15,
    'num_defaults': 1,
    'insured_area': 0,
    'uses_mobile_app': False,
    'uses_weather_forecast': False,
    'uses_market_info': False,
    'uses_soil_testing': False,
    'uses_drip_irrigation': False,
    'has_bank_account': True,
    'recent_default': True
}

score2 = predict_krishi_score(farmer2)
print(f"\n🎯 Krishi Score: {score2['ensemble_score']:.1f} ({score2['category']})")
print(f"   - LightGBM: {score2['lgbm_score']:.1f}")
print(f"   - XGBoost:  {score2['xgb_score']:.1f}")

eligibility2 = check_eligibility(farmer2)
print(f"\n💼 Eligibility: {'✓ ELIGIBLE' if eligibility2['eligible'] else '✗ NOT ELIGIBLE'}")
print(f"   - Confidence: {eligibility2['probability']:.1%}")
print(f"   - Reason: {eligibility2['reason']}")
print(f"   - Passed business rules: {'Yes' if eligibility2['passed_business_rules'] else 'No'}")


# Example 3: Middle-ground farmer
print("\n\n--- Example 3: Average Farmer Profile ---")
farmer3 = {
    'age': 50,
    'gender': 'Female',
    'education_level': 'High School',
    'farming_experience_years': 15,
    'family_size': 4,
    'total_land_area': 4.0,
    'irrigated_land_area': 2.0,
    'land_ownership': 'Owned',
    'equipment_count': 1,
    'annual_income': 250000,
    'annual_expenses': 180000,
    'monthly_income': 20000,
    'monthly_loan_payment': 3000,
    'total_debt': 60000,
    'outstanding_debt': 40000,
    'total_credit_limit': 150000,
    'actual_yield': 25,
    'expected_yield': 28,
    'production_costs': 100000,
    'num_crop_types': 2,
    'num_seasons': 2,
    'total_delay_days': 30,
    'number_of_loans': 2,
    'on_time_payments': 18,
    'total_payments': 20,
    'num_defaults': 0,
    'insured_area': 2.0,
    'uses_mobile_app': True,
    'uses_weather_forecast': True,
    'uses_market_info': False,
    'uses_soil_testing': False,
    'uses_drip_irrigation': True,
    'has_bank_account': True,
    'recent_default': False
}

score3 = predict_krishi_score(farmer3)
print(f"\n🎯 Krishi Score: {score3['ensemble_score']:.1f} ({score3['category']})")
print(f"   - LightGBM: {score3['lgbm_score']:.1f}")
print(f"   - XGBoost:  {score3['xgb_score']:.1f}")

eligibility3 = check_eligibility(farmer3)
print(f"\n💼 Eligibility: {'✓ ELIGIBLE' if eligibility3['eligible'] else '✗ NOT ELIGIBLE'}")
print(f"   - Confidence: {eligibility3['probability']:.1%}")
print(f"   - Reason: {eligibility3['reason']}")


# Batch prediction example
print("\n\n" + "="*70)
print("BATCH PREDICTION EXAMPLE")
print("="*70)

farmers = [farmer1, farmer2, farmer3]
batch_results = []

for i, farmer in enumerate(farmers, 1):
    result = check_eligibility(farmer)
    batch_results.append({
        'Farmer': f'Farmer {i}',
        'Krishi Score': f"{result['krishi_score']:.1f}",
        'Eligible': '✓' if result['eligible'] else '✗',
        'Confidence': f"{result['probability']:.1%}"
    })

# Display as table
results_df = pd.DataFrame(batch_results)
print("\n" + results_df.to_string(index=False))

print("\n" + "="*70)
print("✅ Predictions complete!")
print("="*70)
