"""
Comprehensive stock analysis with guaranteed plot display.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from src.data_collector import StockDataCollector
from src.predictor import StockPredictor

# Set matplotlib backend for better compatibility
plt.switch_backend('Agg')  # Use non-interactive backend
sns.set_style("whitegrid")

def comprehensive_stock_analysis(symbol='AAPL', forecast_days=30):
    """
    Perform comprehensive stock analysis with multiple visualizations.
    """
    
    print(f"🚀 Comprehensive Analysis for {symbol}")
    print("=" * 60)
    
    try:
        # Initialize components
        collector = StockDataCollector()
        predictor = StockPredictor()
        
        # Step 1: Get historical data
        print("📊 Step 1: Fetching historical data...")
        raw_data = collector.fetch_stock_data(symbol, period='1y')
        if raw_data is None:
            print("❌ Failed to fetch data")
            return
        
        print(f"✅ Fetched {len(raw_data)} days of data")
        
        # Step 2: Add technical indicators
        print("📈 Step 2: Adding technical indicators...")
        data_with_indicators = collector.add_technical_indicators(raw_data)
        print(f"✅ Added {len(data_with_indicators.columns) - len(raw_data.columns)} indicators")
        
        # Step 3: Create comprehensive plots
        print("🎨 Step 3: Creating visualizations...")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # Plot 1: Price and Volume
        ax1 = plt.subplot(3, 2, 1)
        ax1.plot(raw_data.index, raw_data['Close'], linewidth=2, color='blue', label='Close Price')
        ax1.plot(raw_data.index, raw_data['High'], linewidth=1, alpha=0.5, color='green', label='High')
        ax1.plot(raw_data.index, raw_data['Low'], linewidth=1, alpha=0.5, color='red', label='Low')
        ax1.set_title(f'{symbol} Stock Price (Last Year)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Volume
        ax2 = plt.subplot(3, 2, 2)
        ax2.bar(raw_data.index, raw_data['Volume'], alpha=0.7, color='lightblue')
        ax2.set_title(f'{symbol} Trading Volume', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Volume')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Moving Averages
        ax3 = plt.subplot(3, 2, 3)
        ax3.plot(data_with_indicators.index, data_with_indicators['Close'], 
                linewidth=2, color='black', label='Close Price')
        if 'SMA_20' in data_with_indicators.columns:
            ax3.plot(data_with_indicators.index, data_with_indicators['SMA_20'], 
                    linewidth=1, color='blue', label='SMA 20', alpha=0.8)
        if 'SMA_50' in data_with_indicators.columns:
            ax3.plot(data_with_indicators.index, data_with_indicators['SMA_50'], 
                    linewidth=1, color='red', label='SMA 50', alpha=0.8)
        ax3.set_title('Price with Moving Averages', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Price ($)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: RSI
        ax4 = plt.subplot(3, 2, 4)
        if 'RSI' in data_with_indicators.columns:
            ax4.plot(data_with_indicators.index, data_with_indicators['RSI'], 
                    linewidth=2, color='purple')
            ax4.axhline(y=70, color='red', linestyle='--', alpha=0.7, label='Overbought')
            ax4.axhline(y=30, color='green', linestyle='--', alpha=0.7, label='Oversold')
            ax4.set_ylim(0, 100)
        ax4.set_title('Relative Strength Index (RSI)', fontsize=14, fontweight='bold')
        ax4.set_ylabel('RSI')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: MACD
        ax5 = plt.subplot(3, 2, 5)
        if all(col in data_with_indicators.columns for col in ['MACD', 'MACD_Signal']):
            ax5.plot(data_with_indicators.index, data_with_indicators['MACD'], 
                    linewidth=2, color='blue', label='MACD')
            ax5.plot(data_with_indicators.index, data_with_indicators['MACD_Signal'], 
                    linewidth=2, color='red', label='Signal')
            if 'MACD_Histogram' in data_with_indicators.columns:
                ax5.bar(data_with_indicators.index, data_with_indicators['MACD_Histogram'], 
                       alpha=0.7, color='gray', label='Histogram')
        ax5.set_title('MACD', fontsize=14, fontweight='bold')
        ax5.set_ylabel('MACD')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Price Distribution
        ax6 = plt.subplot(3, 2, 6)
        ax6.hist(raw_data['Close'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax6.axvline(raw_data['Close'].mean(), color='red', linestyle='--', 
                   label=f'Mean: ${raw_data["Close"].mean():.2f}')
        ax6.set_title('Price Distribution', fontsize=14, fontweight='bold')
        ax6.set_xlabel('Price ($)')
        ax6.set_ylabel('Frequency')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the comprehensive plot
        plot_filename = f'{symbol}_comprehensive_analysis.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"✅ Comprehensive analysis saved as {plot_filename}")
        
        # Step 4: Train model and make predictions
        print("🧠 Step 4: Training model for predictions...")
        model, history, eval_results = predictor.train(symbol, period='1y', model_type='lstm')
        
        print(f"✅ Model trained! RMSE: {eval_results['rmse']:.4f}")
        
        # Step 5: Generate predictions
        print(f"🔮 Step 5: Generating {forecast_days}-day predictions...")
        predictions = predictor.predict_future(symbol, days=forecast_days)
        
        # Step 6: Create prediction plot
        fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Historical prices (last 60 days)
        recent_data = raw_data.tail(60)
        ax1.plot(recent_data.index, recent_data['Close'], 
                linewidth=2, color='blue', label='Historical Price')
        
        # Predictions
        ax1.plot(predictions['Date'], predictions['Predicted_Price'], 
                linewidth=2, color='red', linestyle='--', marker='o', 
                markersize=4, label='Predicted Price')
        
        ax1.set_title(f'{symbol} Price Prediction', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Volume for context
        ax2.bar(recent_data.index, recent_data['Volume'], 
               alpha=0.7, color='lightblue', label='Volume')
        ax2.set_title('Trading Volume', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Volume')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save prediction plot
        pred_filename = f'{symbol}_predictions.png'
        plt.savefig(pred_filename, dpi=300, bbox_inches='tight')
        print(f"✅ Predictions plot saved as {pred_filename}")
        
        # Step 7: Display results
        print(f"\n📊 ANALYSIS RESULTS FOR {symbol}")
        print("=" * 60)
        print(f"Current Price: ${raw_data['Close'].iloc[-1]:.2f}")
        print(f"52-Week High: ${raw_data['High'].max():.2f}")
        print(f"52-Week Low: ${raw_data['Low'].min():.2f}")
        print(f"Average Volume: {raw_data['Volume'].mean():,.0f}")
        
        print(f"\n🔮 PREDICTIONS (Next 10 days):")
        print("-" * 40)
        for i in range(min(10, len(predictions))):
            date = predictions.iloc[i]['Date'].strftime('%Y-%m-%d')
            price = predictions.iloc[i]['Predicted_Price']
            change = ((price - raw_data['Close'].iloc[-1]) / raw_data['Close'].iloc[-1]) * 100
            print(f"{date}: ${price:.2f} ({change:+.1f}%)")
        
        print(f"\n🎯 MODEL PERFORMANCE:")
        print("-" * 40)
        print(f"RMSE: {eval_results['rmse']:.4f}")
        print(f"MAE: {eval_results['mae']:.4f}")
        print(f"Directional Accuracy: {eval_results['directional_accuracy']:.1f}%")
        
        print(f"\n📁 FILES CREATED:")
        print("-" * 40)
        print(f"• {plot_filename} - Comprehensive technical analysis")
        print(f"• {pred_filename} - Price predictions chart")
        
        return predictions
        
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Run comprehensive analysis
    symbol = 'AAPL'  # You can change this to any stock symbol
    predictions = comprehensive_stock_analysis(symbol, forecast_days=30)
    
    if predictions is not None:
        print(f"\n🎉 Analysis completed successfully!")
        print("Check the generated PNG files for visualizations.")
    else:
        print("\n❌ Analysis failed. Check error messages above.")
