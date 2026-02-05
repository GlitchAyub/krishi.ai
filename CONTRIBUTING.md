# Contributing to Krishi Score System

Thank you for considering contributing to the Krishi Score System! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Pull Request Process](#pull-request-process)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Features](#suggesting-features)

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors, regardless of experience level, gender, gender identity, sexual orientation, disability, ethnicity, religion, or nationality.

### Our Standards

**Positive behavior includes:**
- Being respectful and considerate
- Providing constructive feedback
- Accepting constructive criticism gracefully
- Focusing on what's best for the community
- Showing empathy towards others

**Unacceptable behavior includes:**
- Harassment or discriminatory comments
- Personal attacks
- Trolling or insulting comments
- Publishing others' private information
- Any unprofessional conduct

## How Can I Contribute?

### 1. Reporting Bugs

Before creating a bug report:
- Check if the bug has already been reported in [Issues](https://github.com/YOUR_USERNAME/krishi-score-system/issues)
- Try the latest version to see if the bug persists

**When reporting a bug, include:**
- Clear, descriptive title
- Steps to reproduce
- Expected vs actual behavior
- Code samples if applicable
- System information (OS, Python version)
- Error messages and stack traces

**Bug Report Template:**
```markdown
**Description:**
Brief description of the bug

**Steps to Reproduce:**
1. Step one
2. Step two
3. ...

**Expected Behavior:**
What you expected to happen

**Actual Behavior:**
What actually happened

**Environment:**
- OS: [e.g., Windows 10, Ubuntu 20.04]
- Python Version: [e.g., 3.9.5]
- Package Versions: [paste from `pip list`]

**Additional Context:**
Any other relevant information
```

### 2. Suggesting Features

Before suggesting a feature:
- Check if it's already been suggested
- Consider if it aligns with project goals

**Feature Request Template:**
```markdown
**Feature Description:**
Clear description of the feature

**Use Case:**
Why is this feature needed?

**Proposed Solution:**
How would you implement this?

**Alternatives Considered:**
Other approaches you've thought about

**Additional Context:**
Any other relevant information
```

### 3. Code Contributions

We welcome code contributions! Here are areas where you can help:

**High Priority:**
- Improving model accuracy
- Adding unit tests
- Performance optimization
- Documentation improvements
- Bug fixes

**Feature Enhancements:**
- New data sources integration
- Alternative ML models
- Visualization tools
- API enhancements
- Multi-language support

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub
# Then clone your fork
git clone https://github.com/YOUR_USERNAME/krishi-score-system.git
cd krishi-score-system
```

### 2. Set Up Development Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy
```

### 3. Create a Branch

```bash
# Create a feature branch
git checkout -b feature/your-feature-name

# Or bug fix branch
git checkout -b fix/bug-description
```

### 4. Set Up Pre-commit Hooks (Optional)

```bash
# Install pre-commit
pip install pre-commit

# Set up hooks
pre-commit install
```

## Coding Standards

### Python Style Guide

Follow [PEP 8](https://pep8.org/) style guide.

**Use Black for formatting:**
```bash
black src/ api/ tests/
```

**Use flake8 for linting:**
```bash
flake8 src/ api/ tests/
```

**Use type hints:**
```python
def predict_score(farmer_data: Dict[str, Any]) -> float:
    """Predict Krishi Score for a farmer."""
    ...
```

### Code Quality

**Write clean code:**
- Descriptive variable and function names
- Functions should do one thing
- Keep functions short (< 50 lines ideally)
- Add docstrings to all functions and classes
- Comment complex logic

**Docstring format:**
```python
def calculate_score(features: np.ndarray) -> float:
    """
    Calculate Krishi Score from engineered features.

    Args:
        features: Numpy array of engineered features

    Returns:
        Krishi Score between 0 and 900

    Raises:
        ValueError: If features array is invalid
    """
    ...
```

### Testing

**Write tests for new features:**
```python
import pytest
from src.models.krishi_score_model import KrishiScoreModel

def test_score_prediction():
    """Test score prediction is within valid range."""
    model = KrishiScoreModel()
    # ... test code ...
    assert 0 <= score <= 900
```

**Run tests:**
```bash
pytest tests/ -v
```

### Git Commit Messages

**Format:**
```
<type>: <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting)
- `refactor`: Code refactoring
- `test`: Adding tests
- `chore`: Maintenance tasks

**Examples:**
```
feat: Add SHAP explanations for model predictions

Implement SHAP value calculations to explain individual
predictions and improve model transparency.

Closes #123
```

```
fix: Handle missing values in feature engineering

Added proper null handling in agricultural features to
prevent NaN errors during prediction.

Fixes #456
```

## Pull Request Process

### Before Submitting

1. **Update your branch:**
```bash
git checkout main
git pull origin main
git checkout your-branch
git rebase main
```

2. **Run tests:**
```bash
pytest tests/
```

3. **Check code style:**
```bash
black --check src/ api/
flake8 src/ api/
```

4. **Update documentation:**
- Update README if needed
- Add docstrings
- Update CHANGELOG

### Submitting Pull Request

1. **Push your branch:**
```bash
git push origin your-branch
```

2. **Create Pull Request on GitHub:**
- Go to the repository
- Click "New Pull Request"
- Select your branch
- Fill out the PR template

**PR Template:**
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Tests pass locally
- [ ] Added new tests
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Commented complex code
- [ ] Documentation updated
- [ ] No new warnings

## Related Issues
Closes #issue_number
```

### Review Process

1. Maintainers will review your PR
2. Address any feedback
3. Push updates to your branch
4. PR will be merged once approved

## Project Structure

```
krishi-score-system/
├── src/              # Source code
├── api/              # REST API
├── tests/            # Test files (mirror src/ structure)
├── docs/             # Additional documentation
├── data/             # Data (not in git)
├── models/           # Trained models (not in git)
└── notebooks/        # Jupyter notebooks for exploration
```

## Areas for Contribution

### Machine Learning
- Model improvements
- New algorithms
- Feature engineering
- Hyperparameter tuning
- Model explainability

### Backend
- API enhancements
- Performance optimization
- Caching strategies
- Authentication/Authorization
- Rate limiting

### Data
- Data validation
- New data sources
- Data quality checks
- Synthetic data generation

### DevOps
- Docker improvements
- CI/CD pipelines
- Monitoring solutions
- Deployment guides

### Documentation
- Tutorial improvements
- API documentation
- Architecture diagrams
- Use case examples

### Testing
- Unit tests
- Integration tests
- Performance tests
- Test coverage improvements

## Recognition

Contributors will be recognized in:
- README.md Contributors section
- Release notes
- Project documentation

## Questions?

- Open an issue for questions
- Tag with `question` label
- Provide context

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to Krishi Score System! 🌾
