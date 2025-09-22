"""
Simple script to show matplotlib plots with explicit display.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from src.data_collector import StockDataCollector
import warnings
warnings.filterwarnings('ignore')

def create_simple_plot(symbol='TSLA'):
    """Create a simple stock price plot."""
    
    print(f"📊 Creating plot for {symbol}...")
    
    # Get data
    collector = StockDataCollector()
    data = collector.fetch_stock_data(symbol, period='6mo')
    
    if data is None:
        print("Failed to fetch data")
        return
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    # Plot price
    plt.subplot(2, 1, 1)
    plt.plot(data.index, data['Close'], linewidth=2, color='blue', label='Close Price')
    plt.plot(data.index, data['High'], linewidth=1, alpha=0.5, color='green', label='High')
    plt.plot(data.index, data['Low'], linewidth=1, alpha=0.5, color='red', label='Low')
    plt.title(f'{symbol} Stock Price (Last 6 Months)', fontsize=16)
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot volume
    plt.subplot(2, 1, 2)
    plt.bar(data.index, data['Volume'], alpha=0.7, color='lightblue')
    plt.title(f'{symbol} Trading Volume', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Volume')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_file = f'{symbol}_plot.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✅ Plot saved as {plot_file}")
    
    # Show plot
    plt.show()
    
    # Print recent prices
    print(f"\n📈 Recent {symbol} prices:")
    recent_data = data.tail(5)
    for date, row in recent_data.iterrows():
        print(f"   {date.strftime('%Y-%m-%d')}: ${row['Close']:.2f}")

if __name__ == "__main__":
    create_simple_plot('TSLA')
