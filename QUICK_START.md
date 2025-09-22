# 🚀 Quick Start Guide

## Installation Check
```bash
python test_installation.py
```

## Basic Usage

### 1. Run Demo (Recommended First Step)
```bash
python demo.py
```
This will demonstrate the complete workflow with Apple stock.

### 2. Train Your Own Model
```bash
# Basic training
python main.py train --symbol AAPL --period 2y

# Advanced training with attention model
python main.py train --symbol GOOGL --model-type attention_lstm --plot
```

### 3. Make Predictions
```bash
# Simple predictions
python main.py predict --symbol AAPL --forecast-days 30

# Predictions with confidence intervals and visualization
python main.py predict --symbol TSLA --forecast-days 60 --confidence --plot --save
```

### 4. Evaluate Model Performance
```bash
python main.py evaluate --symbol AAPL --plot
```

### 5. Run Trading Strategy Backtest
```bash
python main.py backtest --symbol AAPL --initial-capital 10000 --plot
```

### 6. Technical Analysis
```bash
python main.py technical --symbol AAPL --period 1y
```

## Interactive Analysis

### Jupyter Notebook
```bash
jupyter notebook notebooks/stock_prediction_analysis.ipynb
```

### Python Script Example
```python
from src.predictor import StockPredictor

# Initialize predictor
predictor = StockPredictor()

# Train model
model, history, results = predictor.train('AAPL', period='2y')

# Make predictions
predictions = predictor.predict_future('AAPL', days=30)

# Plot results
predictor.plot_predictions('AAPL')
```

## Command Line Options

### Common Parameters
- `--symbol`: Stock symbol (e.g., AAPL, GOOGL, TSLA)
- `--period`: Data period (1y, 2y, 5y, max)
- `--model-type`: lstm, attention_lstm, ensemble
- `--plot`: Show visualizations
- `--save`: Save results to file

### Model Types
- **lstm**: Standard LSTM model (recommended for beginners)
- **attention_lstm**: LSTM with attention mechanism (better accuracy)
- **ensemble**: Multiple models combined (best accuracy, slower)

## Sample Stocks to Try
- **AAPL**: Apple Inc. (stable, good for learning)
- **GOOGL**: Alphabet Inc. (tech stock)
- **TSLA**: Tesla Inc. (volatile, challenging)
- **MSFT**: Microsoft (consistent performer)
- **AMZN**: Amazon (e-commerce giant)

## Troubleshooting

### Installation Issues
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Data Issues
- Check internet connection
- Try different stock symbol
- Use shorter time period

### Memory Issues
- Reduce batch size in config.py
- Use shorter sequences
- Close other applications

## Performance Tips

### For Better Accuracy
1. Use more historical data (2-5 years)
2. Try attention_lstm or ensemble models
3. Experiment with different technical indicators
4. Use cross-validation for model selection

### For Faster Training
1. Use GPU if available
2. Reduce sequence length
3. Use smaller batch sizes
4. Reduce number of epochs for testing

## Next Steps

1. **Experiment**: Try different stocks and time periods
2. **Customize**: Modify technical indicators in config.py
3. **Extend**: Add new features like news sentiment
4. **Deploy**: Create a web interface or API
5. **Research**: Explore other model architectures

## Support

- Check README.md for detailed documentation
- Review code comments for implementation details
- Use Jupyter notebook for interactive exploration
- Modify config.py for custom settings
