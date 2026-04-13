#!/usr/bin/env python3
"""Setup script for disease outbreak prediction system."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🦠 Disease Outbreak Prediction System Setup")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Test data generation
    if not run_command(
        "python -c \"import sys; sys.path.append('src'); from src.data.generator import OutbreakDataGenerator; generator = OutbreakDataGenerator(); df = generator.generate_features(); print(f'Generated {len(df)} samples')\"",
        "Testing data generation"
    ):
        print("❌ Data generation test failed")
        sys.exit(1)
    
    # Test feature engineering
    if not run_command(
        "python -c \"import sys; sys.path.append('src'); from src.data.generator import OutbreakDataGenerator; from src.features.engineering import FeatureEngineer; generator = OutbreakDataGenerator(); df = generator.generate_features(); engineer = FeatureEngineer(); df_eng = engineer.engineer_features(df); print(f'Engineered {df_eng.shape[1]} features')\"",
        "Testing feature engineering"
    ):
        print("❌ Feature engineering test failed")
        sys.exit(1)
    
    # Create output directories
    output_dirs = ["data/raw", "data/processed", "data/external", "outputs", "assets"]
    for dir_path in output_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✅ Created output directories")
    
    # Run basic training test
    if not run_command(
        "python scripts/train.py --models logistic_regression --output-dir test_outputs",
        "Testing basic model training"
    ):
        print("❌ Model training test failed")
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("  1. Run full training: python scripts/train.py --save-models --generate-plots")
    print("  2. Launch demo: streamlit run demo/app.py")
    print("  3. Explore notebook: jupyter notebook notebooks/01_data_exploration.ipynb")
    print("\n⚠️  Remember: This is for research/education purposes only!")
    print("   Read DISCLAIMER.md for important limitations.")


if __name__ == "__main__":
    main()
