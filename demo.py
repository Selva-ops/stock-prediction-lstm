"""
Quick demo script for stock market prediction system.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.predictor import StockPredictor
from src.trainer import ModelTrainer
import warnings
warnings.filterwarnings('ignore')


def run_demo():
    """Run a quick demonstration of the stock prediction system."""
    
    print("🚀 Stock Market Prediction Demo")
    print("=" * 50)
    
    # Configuration
    symbol = 'AAPL'  # Apple Inc.
    period = '1y'    # 1 year of data
    forecast_days = 30
    
    print(f"📊 Analyzing {symbol} stock")
    print(f"📅 Using {period} of historical data")
    print(f"🔮 Forecasting {forecast_days} days ahead")
    print()
    
    try:
        # Initialize predictor
        predictor = StockPredictor()
        
        # Step 1: Train model
        print("🧠 Step 1: Training LSTM model...")
        model, history, eval_results = predictor.train(
            symbol=symbol,
            period=period,
            model_type='lstm'
        )
        
        print("✅ Model training completed!")
        print(f"   • RMSE: {eval_results['rmse']:.4f}")
        print(f"   • MAE: {eval_results['mae']:.4f}")
        print(f"   • Directional Accuracy: {eval_results['directional_accuracy']:.2f}%")
        print()
        
        # Step 2: Make predictions
        print("🔮 Step 2: Making future predictions...")
        predictions = predictor.predict_future(
            symbol=symbol,
            days=forecast_days
        )
        
        print("✅ Predictions generated!")
        print(f"   • Next 5 days forecast:")
        for i in range(min(5, len(predictions))):
            date = predictions.iloc[i]['Date'].strftime('%Y-%m-%d')
            price = predictions.iloc[i]['Predicted_Price']
            print(f"     {date}: ${price:.2f}")
        print()
        
        # Step 3: Generate trading signals
        print("📈 Step 3: Generating trading signals...")
        signals = predictor.generate_trading_signals(symbol, period)
        
        # Count signals
        buy_signals = len(signals[signals['Signal'] == 1])
        sell_signals = len(signals[signals['Signal'] == -1])
        
        print("✅ Trading signals generated!")
        print(f"   • Buy signals: {buy_signals}")
        print(f"   • Sell signals: {sell_signals}")
        print()
        
        # Step 4: Backtest strategy
        print("💰 Step 4: Backtesting trading strategy...")
        backtest_results = predictor.backtest_strategy(signals, initial_capital=10000)
        
        total_return = backtest_results['total_return'] * 100
        buy_hold_return = backtest_results['buy_hold_return'] * 100
        final_value = backtest_results['final_value']
        
        print("✅ Backtesting completed!")
        print(f"   • Strategy Return: {total_return:.2f}%")
        print(f"   • Buy & Hold Return: {buy_hold_return:.2f}%")
        print(f"   • Final Portfolio Value: ${final_value:,.2f}")
        print(f"   • Sharpe Ratio: {backtest_results['sharpe_ratio']:.4f}")
        print()
        
        # Summary
        print("📋 DEMO SUMMARY")
        print("=" * 50)
        print(f"✅ Successfully trained LSTM model for {symbol}")
        print(f"✅ Generated {forecast_days}-day price forecast")
        print(f"✅ Created trading strategy with {total_return:.1f}% return")
        print(f"✅ {'Outperformed' if total_return > buy_hold_return else 'Underperformed'} buy-and-hold strategy")
        print()
        
        print("🎯 Next Steps:")
        print("• Try different stocks: python main.py predict --symbol GOOGL")
        print("• Experiment with models: python main.py train --model-type attention_lstm")
        print("• Run technical analysis: python main.py technical --symbol TSLA")
        print("• Open the Jupyter notebook for interactive analysis")
        print()
        
        print("🚀 Demo completed successfully!")
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        print("Please check your internet connection and try again.")


if __name__ == "__main__":
    run_demo()
