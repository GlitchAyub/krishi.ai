# GitHub Setup Guide

Complete guide to uploading the Krishi Score System to GitHub.

## Prerequisites

- Git installed on your system
- GitHub account created
- Basic knowledge of git commands

## Step-by-Step Setup

### 1. Initialize Git Repository (if not already done)

```bash
cd c:\Users\codea\Downloads\krishi.ai
git init
```

### 2. Configure Git (First Time Only)

```bash
# Set your name and email
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Or set it only for this repository
git config user.name "Your Name"
git config user.email "your.email@example.com"
```

### 3. Set Up Environment File

```bash
# Copy the example env file
cp .env.example .env

# Edit .env with your settings (this file won't be uploaded to GitHub)
```

### 4. Add Files to Git

```bash
# Check which files will be added (should respect .gitignore)
git status

# Add all files
git add .

# Or add specific files
git add src/ api/ README.md requirements.txt
```

### 5. Make Initial Commit

```bash
# Create your first commit
git commit -m "Initial commit: Krishi Score System

- Add ML models (LightGBM + XGBoost) for score prediction and eligibility
- Add feature engineering pipeline
- Add FastAPI REST API
- Add comprehensive documentation
- Add training scripts and examples"
```

### 6. Create GitHub Repository

**Option A: Using GitHub Web Interface**
1. Go to https://github.com/new
2. Enter repository name: `krishi-score-system` (or your choice)
3. Add description: "ML-based credit scoring system for farmers using LightGBM and XGBoost"
4. Choose visibility: Public or Private
5. **DON'T** initialize with README (we already have one)
6. Click "Create repository"

**Option B: Using GitHub CLI (if installed)**
```bash
gh repo create krishi-score-system --public --source=. --remote=origin
```

### 7. Connect Local Repo to GitHub

```bash
# Add GitHub as remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/krishi-score-system.git

# Verify remote
git remote -v
```

### 8. Push to GitHub

```bash
# Push to main branch (or master, depending on your default)
git branch -M main
git push -u origin main
```

### 9. Verify Upload

1. Go to your GitHub repository URL
2. Check that all files are uploaded
3. Verify README is displayed correctly

## What Gets Uploaded vs Excluded

### ✅ Uploaded to GitHub:
- Source code (`src/`, `api/`)
- Documentation (`.md` files)
- Configuration templates (`.env.example`)
- Requirements (`requirements.txt`)
- Training scripts (`train_models.py`, `example_usage.py`)
- Directory structure (`.gitkeep` files)
- License and contributing guidelines

### ❌ Excluded from GitHub (via `.gitignore`):
- Trained models (`models/*.pkl`) - too large
- Data files (`data/raw/*.csv`) - potentially sensitive
- Environment variables (`.env`) - contains secrets
- Python cache (`__pycache__/`)
- Virtual environments (`venv/`, `env/`)
- IDE files (`.vscode/`, `.idea/`)
- Log files (`*.log`)

## Post-Upload Setup

### 10. Add Repository Topics (Optional)

On GitHub repository page:
1. Click "Add topics"
2. Add relevant tags:
   - `machine-learning`
   - `credit-scoring`
   - `agriculture`
   - `lgbm`
   - `xgboost`
   - `fastapi`
   - `farmers`
   - `python`

### 11. Create Releases (Optional)

```bash
# Tag a version
git tag -a v1.0.0 -m "Initial release - Krishi Score System v1.0.0"
git push origin v1.0.0
```

Then create a release on GitHub with release notes.

### 12. Enable GitHub Pages (Optional)

If you want to host documentation:
1. Go to Settings > Pages
2. Select source: Deploy from branch
3. Choose `main` branch and `/docs` folder
4. Save

### 13. Add Badges to README (Optional)

Add these to the top of your README.md:

```markdown
![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-success)
```

## Common Git Commands

### Daily Workflow

```bash
# Check status
git status

# Add changes
git add .

# Commit changes
git commit -m "Description of changes"

# Push to GitHub
git push origin main

# Pull latest changes
git pull origin main
```

### Working with Branches

```bash
# Create new branch
git checkout -b feature/new-model

# Switch branches
git checkout main

# Merge branch
git merge feature/new-model

# Delete branch
git branch -d feature/new-model
```

### Undo Changes

```bash
# Discard changes in working directory
git checkout -- filename

# Unstage files
git reset HEAD filename

# Undo last commit (keep changes)
git reset --soft HEAD~1

# Undo last commit (discard changes)
git reset --hard HEAD~1
```

## Sharing Models (Large Files)

Since trained models are excluded from git, share them using:

### Option 1: Git LFS (Large File Storage)

```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "models/*.pkl"

# Add and commit
git add .gitattributes
git add models/
git commit -m "Add trained models via Git LFS"
git push
```

### Option 2: Cloud Storage

Upload models to:
- Google Drive
- AWS S3
- Dropbox
- Hugging Face Hub

Add download instructions to README.

### Option 3: Release Artifacts

Attach model files to GitHub Releases:
1. Create a new release
2. Upload model files as release assets
3. Users can download from releases page

## Security Best Practices

### ⚠️ Never Commit:
- `.env` files (contain secrets)
- API keys
- Passwords
- Database credentials
- Private data

### ✅ Always:
- Use `.env.example` as template
- Add sensitive patterns to `.gitignore`
- Review files before committing: `git diff --cached`
- Keep secrets in environment variables

## Troubleshooting

### Problem: "Repository not found"
**Solution:**
- Verify remote URL: `git remote -v`
- Check repository name and username
- Ensure you have access permissions

### Problem: "Failed to push - updates were rejected"
**Solution:**
```bash
# Pull latest changes first
git pull origin main --rebase
git push origin main
```

### Problem: Accidentally committed sensitive file
**Solution:**
```bash
# Remove from git but keep locally
git rm --cached filename
echo "filename" >> .gitignore
git commit -m "Remove sensitive file"
git push
```

### Problem: Large file rejected
**Solution:**
- File > 100MB requires Git LFS
- Or exclude from git and use alternative sharing method

## Collaboration

### Inviting Collaborators

1. Go to Settings > Collaborators
2. Click "Add people"
3. Enter their GitHub username
4. They'll receive an invitation email

### Setting Up Branch Protection

1. Go to Settings > Branches
2. Add rule for `main` branch
3. Enable:
   - Require pull request reviews
   - Require status checks
   - Include administrators

## Continuous Integration (Optional)

Create `.github/workflows/tests.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.9
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          pytest tests/
```

## Resources

- [GitHub Docs](https://docs.github.com/)
- [Git Documentation](https://git-scm.com/doc)
- [Git LFS](https://git-lfs.github.com/)
- [GitHub Actions](https://docs.github.com/en/actions)

## Quick Reference Card

```bash
# Setup
git init
git remote add origin <url>

# Daily workflow
git status
git add .
git commit -m "message"
git push origin main

# Branching
git checkout -b feature-name
git merge feature-name

# Undo
git reset --soft HEAD~1  # Undo commit, keep changes
git checkout -- file     # Discard changes
```

---

**Need Help?** Open an issue on GitHub or consult the [Git documentation](https://git-scm.com/doc).
