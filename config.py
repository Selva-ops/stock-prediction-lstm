"""
Configuration settings for the stock market prediction model.
"""

import os

# Data settings
DATA_DIR = "data"
MODEL_DIR = "models"
NOTEBOOK_DIR = "notebooks"

# Create directories if they don't exist
for directory in [DATA_DIR, MODEL_DIR, NOTEBOOK_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model hyperparameters
MODEL_CONFIG = {
    'sequence_length': 60,  # Number of days to look back
    'lstm_units': [128, 64, 32],  # LSTM layer units
    'dropout_rate': 0.2,
    'dense_units': 25,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
    'validation_split': 0.2,
    'early_stopping_patience': 15,
    'reduce_lr_patience': 10
}

# Technical indicators configuration
TECHNICAL_INDICATORS = {
    'sma_periods': [5, 10, 20, 50],
    'ema_periods': [12, 26],
    'rsi_period': 14,
    'macd_fast': 12,
    'macd_slow': 26,
    'macd_signal': 9,
    'bb_period': 20,
    'bb_std': 2
}

# Data preprocessing
PREPROCESSING_CONFIG = {
    'train_size': 0.8,
    'feature_range': (0, 1),
    'target_column': 'Close',
    'volume_threshold': 1000  # Minimum volume threshold
}

# Prediction settings
PREDICTION_CONFIG = {
    'default_forecast_days': 30,
    'confidence_interval': 0.95,
    'plot_last_days': 100
}

# Default stock symbols for testing
DEFAULT_SYMBOLS = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']

# API settings
API_CONFIG = {
    'max_retries': 3,
    'retry_delay': 1,  # seconds
    'timeout': 30  # seconds
}
