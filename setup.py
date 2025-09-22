"""
Setup script for Stock Market Prediction project.
"""

import os
import subprocess
import sys


def create_directories():
    """Create necessary directories."""
    directories = ['data', 'models', 'notebooks', 'logs']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"📁 Directory already exists: {directory}")


def install_requirements():
    """Install required packages."""
    print("📦 Installing required packages...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        print("Please install packages manually: pip install -r requirements.txt")


def check_tensorflow():
    """Check if TensorFlow is working correctly."""
    print("🔍 Checking TensorFlow installation...")
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        # Check for GPU
        if tf.config.list_physical_devices('GPU'):
            print("🚀 GPU support detected!")
        else:
            print("💻 Using CPU (consider GPU for faster training)")
            
    except ImportError:
        print("❌ TensorFlow not found. Please install: pip install tensorflow")


def verify_installation():
    """Verify that all components are working."""
    print("🧪 Verifying installation...")
    
    try:
        # Test imports
        sys.path.append('src')
        from src.data_collector import StockDataCollector
        from src.model import StockPredictionModel
        from src.trainer import ModelTrainer
        from src.predictor import StockPredictor
        
        print("✅ All modules imported successfully!")
        
        # Test data collection
        collector = StockDataCollector()
        test_data = collector.fetch_stock_data('AAPL', period='5d')
        
        if test_data is not None and not test_data.empty:
            print("✅ Data collection working!")
        else:
            print("⚠️  Data collection may have issues")
            
    except Exception as e:
        print(f"❌ Verification failed: {e}")


def main():
    """Main setup function."""
    print("🚀 Setting up Stock Market Prediction System")
    print("=" * 50)
    
    # Create directories
    create_directories()
    print()
    
    # Install requirements
    install_requirements()
    print()
    
    # Check TensorFlow
    check_tensorflow()
    print()
    
    # Verify installation
    verify_installation()
    print()
    
    print("🎉 Setup completed!")
    print()
    print("🚀 Quick Start:")
    print("• Run demo: python demo.py")
    print("• Train model: python main.py train --symbol AAPL")
    print("• Make predictions: python main.py predict --symbol AAPL")
    print("• Open Jupyter notebook: jupyter notebook notebooks/")
    print()
    print("📚 Documentation: See README.md for detailed usage")


if __name__ == "__main__":
    main()
