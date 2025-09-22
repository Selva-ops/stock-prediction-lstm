"""
Data collection and preprocessing module for stock market data.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import ta
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

from config import TECHNICAL_INDICATORS, PREPROCESSING_CONFIG, API_CONFIG


class StockDataCollector:
    """Handles stock data collection and preprocessing."""
    
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=PREPROCESSING_CONFIG['feature_range'])
        self.feature_columns = []
        self.raw_data = None
        self.processed_data = None
        
    def fetch_stock_data(self, symbol, period="2y", interval="1d"):
        """
        Fetch stock data from Yahoo Finance.
        
        Args:
            symbol (str): Stock symbol (e.g., 'AAPL')
            period (str): Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval (str): Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        
        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        try:
            print(f"Fetching data for {symbol}...")
            stock = yf.Ticker(symbol)
            data = stock.history(period=period, interval=interval)
            
            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Clean column names
            data.columns = [col.replace(' ', '_') for col in data.columns]
            
            # Remove timezone info if present
            if data.index.tz is not None:
                data.index = data.index.tz_localize(None)
            
            # Filter out low volume days
            if 'Volume' in data.columns:
                data = data[data['Volume'] > PREPROCESSING_CONFIG['volume_threshold']]
            
            self.raw_data = data
            print(f"Successfully fetched {len(data)} data points for {symbol}")
            return data
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            return None
    
    def add_technical_indicators(self, data):
        """
        Add technical indicators to the dataset.
        
        Args:
            data (pd.DataFrame): Raw stock data
            
        Returns:
            pd.DataFrame: Data with technical indicators
        """
        df = data.copy()
        
        try:
            # Simple Moving Averages
            for period in TECHNICAL_INDICATORS['sma_periods']:
                df[f'SMA_{period}'] = ta.trend.sma_indicator(df['Close'], window=period)
            
            # Exponential Moving Averages
            for period in TECHNICAL_INDICATORS['ema_periods']:
                df[f'EMA_{period}'] = ta.trend.ema_indicator(df['Close'], window=period)
            
            # RSI
            df['RSI'] = ta.momentum.rsi(df['Close'], window=TECHNICAL_INDICATORS['rsi_period'])
            
            # MACD
            macd = ta.trend.MACD(
                df['Close'],
                window_fast=TECHNICAL_INDICATORS['macd_fast'],
                window_slow=TECHNICAL_INDICATORS['macd_slow'],
                window_sign=TECHNICAL_INDICATORS['macd_signal']
            )
            df['MACD'] = macd.macd()
            df['MACD_Signal'] = macd.macd_signal()
            df['MACD_Histogram'] = macd.macd_diff()
            
            # Bollinger Bands
            bb = ta.volatility.BollingerBands(
                df['Close'],
                window=TECHNICAL_INDICATORS['bb_period'],
                window_dev=TECHNICAL_INDICATORS['bb_std']
            )
            df['BB_Upper'] = bb.bollinger_hband()
            df['BB_Lower'] = bb.bollinger_lband()
            df['BB_Middle'] = bb.bollinger_mavg()
            df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
            df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
            
            # Volume indicators
            df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
            
            # Price change indicators
            df['Price_Change'] = df['Close'].pct_change()
            df['High_Low_Ratio'] = df['High'] / df['Low']
            df['Open_Close_Ratio'] = df['Open'] / df['Close']
            
            # Volatility indicators
            df['Volatility'] = df['Price_Change'].rolling(window=20).std()
            
            # Support and Resistance levels
            df['Support'] = df['Low'].rolling(window=20).min()
            df['Resistance'] = df['High'].rolling(window=20).max()
            df['Support_Distance'] = (df['Close'] - df['Support']) / df['Close']
            df['Resistance_Distance'] = (df['Resistance'] - df['Close']) / df['Close']
            
            print(f"Added {len(df.columns) - len(data.columns)} technical indicators")
            return df
            
        except Exception as e:
            print(f"Error adding technical indicators: {str(e)}")
            return data
    
    def prepare_features(self, data):
        """
        Prepare features for model training.
        
        Args:
            data (pd.DataFrame): Data with technical indicators
            
        Returns:
            pd.DataFrame: Processed data ready for model training
        """
        df = data.copy()
        
        # Remove rows with NaN values
        df = df.dropna()
        
        # Select feature columns (exclude target column)
        target_col = PREPROCESSING_CONFIG['target_column']
        feature_cols = [col for col in df.columns if col != target_col]
        
        # Store feature column names
        self.feature_columns = feature_cols + [target_col]
        
        # Reorder columns to have target column last
        df = df[feature_cols + [target_col]]
        
        print(f"Prepared {len(feature_cols)} features for training")
        print(f"Feature columns: {feature_cols[:10]}..." if len(feature_cols) > 10 else f"Feature columns: {feature_cols}")
        
        return df
    
    def create_sequences(self, data, sequence_length):
        """
        Create sequences for LSTM training.
        
        Args:
            data (np.array): Scaled data
            sequence_length (int): Length of input sequences
            
        Returns:
            tuple: (X, y) sequences for training
        """
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            # Use all features except the last column (target) for X
            X.append(data[i-sequence_length:i, :-1])
            # Use only the target column (last column) for y
            y.append(data[i, -1])
        
        return np.array(X), np.array(y)
    
    def preprocess_data(self, symbol, period="2y", sequence_length=60):
        """
        Complete preprocessing pipeline.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            sequence_length (int): Length of input sequences
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, scaler)
        """
        # Fetch raw data
        raw_data = self.fetch_stock_data(symbol, period)
        if raw_data is None:
            return None, None, None, None, None
        
        # Add technical indicators
        data_with_indicators = self.add_technical_indicators(raw_data)
        
        # Prepare features
        processed_data = self.prepare_features(data_with_indicators)
        self.processed_data = processed_data
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(processed_data.values)
        
        # Create sequences
        X, y = self.create_sequences(scaled_data, sequence_length)
        
        # Split into train and test sets
        train_size = int(len(X) * PREPROCESSING_CONFIG['train_size'])
        
        X_train = X[:train_size]
        X_test = X[train_size:]
        y_train = y[:train_size]
        y_test = y[train_size:]
        
        print(f"Training data shape: X={X_train.shape}, y={y_train.shape}")
        print(f"Testing data shape: X={X_test.shape}, y={y_test.shape}")
        
        return X_train, X_test, y_train, y_test, self.scaler
    
    def get_latest_sequence(self, sequence_length):
        """
        Get the latest sequence for prediction.
        
        Args:
            sequence_length (int): Length of input sequence
            
        Returns:
            np.array: Latest sequence for prediction
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Run preprocess_data first.")
        
        # Scale the data
        scaled_data = self.scaler.transform(self.processed_data.values)
        
        # Get the last sequence (excluding target column)
        latest_sequence = scaled_data[-sequence_length:, :-1]
        
        return latest_sequence.reshape(1, sequence_length, -1)
    
    def inverse_transform_predictions(self, predictions):
        """
        Inverse transform predictions to original scale.
        
        Args:
            predictions (np.array): Scaled predictions
            
        Returns:
            np.array: Predictions in original scale
        """
        # Create dummy array with same shape as original data
        dummy = np.zeros((len(predictions), len(self.feature_columns)))
        dummy[:, -1] = predictions  # Put predictions in the target column position
        
        # Inverse transform
        inverse_transformed = self.scaler.inverse_transform(dummy)
        
        # Return only the target column
        return inverse_transformed[:, -1]
