"""
Quick stock analysis script - just change the symbol and run!
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Change this to any stock symbol you want to analyze
STOCK_SYMBOL = 'GOOGL'  # Try: AAPL, GOOGL, TSLA, MSFT, AMZN, NVDA

# Import and run analysis
from comprehensive_analysis import comprehensive_stock_analysis

if __name__ == "__main__":
    print(f"🚀 Analyzing {STOCK_SYMBOL}...")
    predictions = comprehensive_stock_analysis(STOCK_SYMBOL, forecast_days=30)
    
    if predictions is not None:
        print(f"\n✅ Analysis complete! Check {STOCK_SYMBOL}_comprehensive_analysis.png and {STOCK_SYMBOL}_predictions.png")
    else:
        print(f"\n❌ Analysis failed for {STOCK_SYMBOL}")
