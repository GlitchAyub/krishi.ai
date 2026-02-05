# Krishi Score System - Project Summary

## What This System Does

The Krishi Score System is a complete ML-based credit scoring platform for farmers that:

1. **Predicts Krishi Score (0-900)** - A creditworthiness score similar to CIBIL/FICO for farmers
2. **Determines Loan Eligibility** - Binary classification (Eligible/Not Eligible)
3. **Provides Recommendations** - Actionable insights to improve scores

## Technology Stack

### Machine Learning
- **LightGBM** - Gradient boosting for high performance
- **XGBoost** - Alternative gradient boosting for ensemble
- **scikit-learn** - Preprocessing and evaluation
- **Optuna** - Hyperparameter optimization
- **SMOTE** - Handling class imbalance

### Backend
- **FastAPI** - Modern, fast web framework
- **Uvicorn** - ASGI server
- **Pydantic** - Data validation
- **python-dotenv** - Environment management

### Data Processing
- **pandas** - Data manipulation
- **numpy** - Numerical operations

## Project Structure

```
krishi.ai/
├── 📁 src/                          # Source code
│   ├── 📁 data/
│   │   └── feature_engineering.py   # 40+ automated features
│   ├── 📁 models/
│   │   ├── krishi_score_model.py    # Score prediction (regression)
│   │   └── eligibility_model.py     # Eligibility (classification)
│   └── 📁 utils/
│       └── config.py                # Centralized configuration
│
├── 📁 api/
│   └── app.py                       # FastAPI REST API
│
├── 📁 data/
│   ├── raw/                         # Raw data (excluded from git)
│   └── processed/                   # Processed data (excluded from git)
│
├── 📁 models/                       # Trained models (excluded from git)
│
├── 📄 train_models.py               # Complete training pipeline
├── 📄 example_usage.py              # Usage examples
├── 📄 run.py                        # Easy server startup
│
├── 📄 requirements.txt              # Python dependencies
├── 📄 .env.example                  # Environment template
├── 📄 .gitignore                    # Git exclusions
│
└── 📚 Documentation/
    ├── README.md                    # Main documentation
    ├── QUICKSTART.md                # 5-minute setup guide
    ├── KRISHI_SCORE_DESIGN.md       # Detailed design
    ├── FLOW_DIAGRAM.md              # System flow
    ├── GITHUB_SETUP.md              # GitHub upload guide
    └── LICENSE                      # MIT License
```

## Key Features

### 1. Comprehensive Data Collection
- **60+ data points** across 6 categories:
  - Demographics (age, education, experience)
  - Land & Assets (area, irrigation, equipment)
  - Financial (income, debt, expenses)
  - Credit History (loans, repayments, defaults)
  - Agricultural Performance (yields, costs, crops)
  - Sustainability (insurance, technology adoption)

### 2. Advanced Feature Engineering
Automatically creates 40+ features:
- Financial ratios (debt-to-income, savings rate)
- Agricultural metrics (yield efficiency, profit margin)
- Credit indicators (repayment consistency, default history)
- Sustainability scores (tech adoption, insurance coverage)
- Interaction features (risk scores, income stability)

### 3. Ensemble ML Models

**Krishi Score Model (Regression)**
- LightGBM + XGBoost ensemble
- Predicts continuous score 0-900
- Weighted average or stacking
- RMSE, MAE, R² evaluation

**Eligibility Model (Classification)**
- LightGBM + XGBoost voting classifier
- Binary prediction (eligible/not eligible)
- SMOTE for class imbalance
- Business rules integration
- AUC-ROC, F1, Precision, Recall metrics

### 4. Production-Ready API

**REST API with FastAPI**
- `/predict-score` - Get Krishi Score
- `/check-eligibility` - Check loan eligibility
- `/batch-predict` - Bulk predictions
- Auto-generated documentation (Swagger UI)
- Environment-based configuration
- Error handling and validation

### 5. Comprehensive Configuration

**Environment Variables (.env)**
- API settings (host, port, workers)
- Model paths
- Score thresholds
- Eligibility criteria
- Feature flags
- External service credentials

**Config File (config.py)**
- Model hyperparameters
- Score categories
- Feature weights
- Business rules
- Validation rules

## Score System

### Categories

| Score | Category | Risk Level |
|-------|----------|-----------|
| 851-900 | Excellent | Minimal |
| 751-850 | Very Good | Low |
| 651-750 | Good | Moderate-Low |
| 501-650 | Fair | Moderate |
| 301-500 | Poor | High |
| 0-300 | Very Poor | Very High |

### Eligibility Criteria

Must meet ALL:
- ✓ Krishi Score ≥ 500
- ✓ Debt-to-Income Ratio < 50%
- ✓ Land Area ≥ 0.5 acres
- ✓ Active Bank Account
- ✓ No Recent Defaults

## Usage Examples

### Python API
```python
import joblib

# Load models
score_model = joblib.load('models/krishi_score_model.pkl')
feature_engineer = joblib.load('models/feature_engineer.pkl')

# Predict
features = feature_engineer.transform(farmer_data)
score = score_model.predict(features)[0]  # Returns 0-900
```

### REST API
```bash
curl -X POST http://localhost:8000/predict-score \
  -H "Content-Type: application/json" \
  -d '{"age": 45, "total_land_area": 5.0, ...}'
```

### Command Line
```bash
# Train models
python train_models.py

# Test predictions
python example_usage.py

# Start API
python run.py
```

## Model Performance

Expected performance with sample data:
- **Krishi Score RMSE**: ~45 points
- **Krishi Score R²**: ~0.85
- **Eligibility AUC-ROC**: ~0.88
- **Eligibility F1-Score**: ~0.82

*Note: Performance will vary with real data quality and size*

## GitHub Setup

### Files Included in Git
✅ Source code, documentation, configs, scripts

### Files Excluded from Git
❌ Models (.pkl), data files, .env, cache, logs

### Upload Steps
```bash
# Initialize and commit
git init
git add .
git commit -m "Initial commit"

# Create GitHub repo and push
git remote add origin https://github.com/YOUR_USERNAME/krishi-score.git
git push -u origin main
```

See [GITHUB_SETUP.md](GITHUB_SETUP.md) for complete guide.

## Environment Setup

```bash
# Required
cp .env.example .env

# Configure
API_HOST=0.0.0.0
API_PORT=8000
MODEL_DIR=models
MIN_ELIGIBILITY_SCORE=500
```

## Dependencies

**Core ML Libraries:**
- lightgbm==4.1.0
- xgboost==2.0.3
- scikit-learn==1.3.0
- optuna==3.4.0
- imbalanced-learn==0.11.0

**API & Server:**
- fastapi==0.104.1
- uvicorn==0.24.0
- pydantic==2.5.0

**Data Processing:**
- pandas==2.0.3
- numpy==1.24.3

**Configuration:**
- python-dotenv==1.0.0

See [requirements.txt](requirements.txt) for complete list.

## Customization

### Adjust Score Thresholds
Edit `src/utils/config.py`:
```python
MIN_ELIGIBILITY_SCORE = 500  # Change minimum
```

### Modify Business Rules
Edit `src/models/eligibility_model.py`:
```python
def check_eligibility_with_rules(farmer_data):
    # Add custom rules
```

### Tune Hyperparameters
Run optimization:
```python
best_params = model.tune_hyperparameters(
    X_train, y_train, X_val, y_val,
    n_trials=100
)
```

## Deployment Options

### 1. Local
```bash
python run.py
```

### 2. Docker
```bash
docker build -t krishi-score-api .
docker run -p 8000:8000 krishi-score-api
```

### 3. Cloud
- AWS EC2/Lambda
- Google Cloud Run
- Azure App Service
- Heroku

## Future Enhancements

- [ ] Real-time data integration (weather, market prices)
- [ ] Satellite imagery analysis (crop health)
- [ ] Multi-language support
- [ ] Mobile app
- [ ] Explainable AI (SHAP values)
- [ ] Automated retraining pipeline
- [ ] Model monitoring dashboard

## License

MIT License - See [LICENSE](LICENSE) file

## Support

- 📖 [Documentation](README.md)
- 🚀 [Quick Start](QUICKSTART.md)
- 📊 [Design Details](KRISHI_SCORE_DESIGN.md)
- 🔄 [System Flow](FLOW_DIAGRAM.md)
- 💻 [GitHub Setup](GITHUB_SETUP.md)

## Credits

Built with ❤️ for farmers using:
- LightGBM (Microsoft)
- XGBoost (DMLC)
- FastAPI (Sebastián Ramírez)
- scikit-learn (BSD)

---

**Ready to upload to GitHub?** Follow [GITHUB_SETUP.md](GITHUB_SETUP.md)
