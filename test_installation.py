"""
Test script to verify the installation and basic functionality.
"""

def test_imports():
    """Test if all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow: {tf.__version__}")
    except ImportError as e:
        print(f"❌ TensorFlow: {e}")
        return False
    
    try:
        import yfinance as yf
        print("✅ yfinance: OK")
    except ImportError as e:
        print(f"❌ yfinance: {e}")
        return False
    
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        import sklearn
        print("✅ Data science libraries: OK")
    except ImportError as e:
        print(f"❌ Data science libraries: {e}")
        return False
    
    return True


def test_data_collection():
    """Test basic data collection functionality."""
    print("\n📊 Testing data collection...")
    
    try:
        import yfinance as yf
        
        # Test fetching a small amount of data
        ticker = yf.Ticker("AAPL")
        data = ticker.history(period="5d")
        
        if not data.empty:
            print(f"✅ Data collection: Fetched {len(data)} days of AAPL data")
            print(f"   Latest close price: ${data['Close'].iloc[-1]:.2f}")
            return True
        else:
            print("❌ Data collection: No data received")
            return False
            
    except Exception as e:
        print(f"❌ Data collection: {e}")
        return False


def test_model_creation():
    """Test basic model creation."""
    print("\n🧠 Testing model creation...")
    
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        
        # Create a simple LSTM model
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(60, 10)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        print(f"✅ Model creation: {model.count_params():,} parameters")
        return True
        
    except Exception as e:
        print(f"❌ Model creation: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 Stock Market Prediction System - Installation Test")
    print("=" * 60)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed. Please install missing packages.")
        return
    
    # Test data collection
    if not test_data_collection():
        print("\n❌ Data collection test failed. Check internet connection.")
        return
    
    # Test model creation
    if not test_model_creation():
        print("\n❌ Model creation test failed. Check TensorFlow installation.")
        return
    
    print("\n" + "=" * 60)
    print("🎉 All tests passed! The system is ready to use.")
    print("\n🚀 Next steps:")
    print("• Run demo: python demo.py")
    print("• Train model: python main.py train --symbol AAPL")
    print("• Make predictions: python main.py predict --symbol AAPL")
    print("• Open Jupyter notebook for interactive analysis")


if __name__ == "__main__":
    main()
