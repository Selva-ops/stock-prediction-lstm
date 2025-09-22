"""
Quick script to generate and display plots for stock predictions.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from src.predictor import StockPredictor


def plot_predictions_simple(symbol='AAPL', days=30):
    """Generate and display prediction plots."""
    
    print(f"🚀 Generating predictions and plots for {symbol}")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = StockPredictor()
        
        # Train model (this will take a few minutes)
        print("🧠 Training model...")
        model, history, eval_results = predictor.train(
            symbol=symbol,
            period='1y',
            model_type='lstm'
        )
        
        print(f"✅ Model trained! RMSE: {eval_results['rmse']:.4f}")
        
        # Make predictions
        print(f"🔮 Making {days}-day predictions...")
        predictions = predictor.predict_future(symbol, days=days)
        
        # Display predictions
        print("\n📊 Next 10 days forecast:")
        for i in range(min(10, len(predictions))):
            date = predictions.iloc[i]['Date'].strftime('%Y-%m-%d')
            price = predictions.iloc[i]['Predicted_Price']
            print(f"   {date}: ${price:.2f}")
        
        # Generate and show plots
        print("\n📈 Generating plots...")
        predictor.plot_predictions(symbol, days_back=60)
        
        # Show technical analysis
        print("📊 Generating technical analysis...")
        predictor.plot_technical_analysis(symbol, period='6mo')
        
        print("\n🎉 Plots generated successfully!")
        print("Check the plot windows that should have opened.")
        
        return predictions
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


if __name__ == "__main__":
    # You can change the symbol here
    symbol = 'TSLA'  # Tesla
    forecast_days = 30
    
    predictions = plot_predictions_simple(symbol, forecast_days)
    
    if predictions is not None:
        print(f"\n✅ Successfully generated plots for {symbol}!")
        print("The plots should be displayed in separate windows.")
    else:
        print("\n❌ Failed to generate plots. Check the error messages above.")
