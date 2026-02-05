"""
Simple script to run the Krishi Score API
Usage: python run.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if models exist
model_dir = Path('models')
required_models = [
    'krishi_score_model.pkl',
    'eligibility_model.pkl',
    'feature_engineer.pkl'
]

missing_models = []
for model_file in required_models:
    if not (model_dir / model_file).exists():
        missing_models.append(model_file)

if missing_models:
    print("⚠️  Missing trained models:")
    for model in missing_models:
        print(f"   - {model}")
    print("\n💡 Please train the models first:")
    print("   python train_models.py\n")

    response = input("Do you want to train models now? (y/n): ")
    if response.lower() == 'y':
        print("\n🚀 Starting model training...\n")
        os.system(f"{sys.executable} train_models.py")
    else:
        print("\n⚠️  Starting API without trained models (development mode)")

# Import and run the API
print("\n" + "="*70)
print("Starting Krishi Score API Server")
print("="*70 + "\n")

# Import uvicorn and app
import uvicorn
from api.app import app, API_HOST, API_PORT, ENVIRONMENT

reload = os.getenv('API_RELOAD', 'True').lower() == 'true'
workers = int(os.getenv('API_WORKERS', 1))

print(f"🌐 Host: {API_HOST}")
print(f"🔌 Port: {API_PORT}")
print(f"🏷️  Environment: {ENVIRONMENT}")
print(f"🔄 Auto-reload: {reload}")
print(f"\n📖 API Documentation: http://{API_HOST}:{API_PORT}/docs")
print(f"📊 Alternative docs: http://{API_HOST}:{API_PORT}/redoc")
print(f"\n⏹️  Press CTRL+C to stop the server\n")
print("="*70 + "\n")

try:
    uvicorn.run(
        "api.app:app",
        host=API_HOST,
        port=API_PORT,
        reload=reload,
        workers=workers if not reload else 1
    )
except KeyboardInterrupt:
    print("\n\n✅ Server stopped gracefully")
except Exception as e:
    print(f"\n❌ Error starting server: {e}")
    sys.exit(1)
