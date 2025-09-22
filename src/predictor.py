"""
Prediction and visualization module for stock market forecasting.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from src.data_collector import StockDataCollector
from src.model import StockPredictionModel
from src.trainer import ModelTrainer
from config import MODEL_DIR, PREDICTION_CONFIG, MODEL_CONFIG


class StockPredictor:
    """Main class for stock price prediction and visualization."""
    
    def __init__(self):
        self.data_collector = StockDataCollector()
        self.model = None
        self.scaler = None
        self.symbol = None
        self.predictions = None
        self.actual_prices = None
        
    def load_model(self, model_path, scaler_path):
        """
        Load trained model and scaler.
        
        Args:
            model_path (str): Path to saved model
            scaler_path (str): Path to saved scaler
        """
        self.model = StockPredictionModel()
        self.model.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        print(f"Model and scaler loaded successfully")
    
    def train(self, symbol, period="2y", model_type='lstm'):
        """
        Train a new model for the given symbol.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            model_type (str): Type of model to train
            
        Returns:
            tuple: (model, training_history, evaluation_results)
        """
        self.symbol = symbol
        trainer = ModelTrainer()
        
        # Train model
        model, history, eval_results = trainer.train_model(
            symbol=symbol,
            period=period,
            model_type=model_type,
            save_model=True
        )
        
        self.model = model
        self.scaler = trainer.data_collector.scaler
        
        return model, history, eval_results
    
    def predict_future(self, symbol, days=30, model_path=None, scaler_path=None):
        """
        Predict future stock prices.
        
        Args:
            symbol (str): Stock symbol
            days (int): Number of days to predict
            model_path (str): Path to saved model (optional)
            scaler_path (str): Path to saved scaler (optional)
            
        Returns:
            pd.DataFrame: Predictions with dates
        """
        self.symbol = symbol
        
        # Load model if paths provided
        if model_path and scaler_path:
            self.load_model(model_path, scaler_path)
        
        if self.model is None or self.scaler is None:
            raise ValueError("Model and scaler must be loaded or trained first")
        
        print(f"Predicting {days} days ahead for {symbol}...")
        
        # Get latest data
        raw_data = self.data_collector.fetch_stock_data(symbol, period="1y")
        if raw_data is None:
            raise ValueError(f"Failed to fetch data for {symbol}")
        
        # Process data
        data_with_indicators = self.data_collector.add_technical_indicators(raw_data)
        processed_data = self.data_collector.prepare_features(data_with_indicators)
        
        # Get latest sequence
        sequence_length = MODEL_CONFIG['sequence_length']
        scaled_data = self.scaler.transform(processed_data.values)
        
        # Prepare for prediction
        predictions = []
        current_sequence = scaled_data[-sequence_length:, :-1]  # Exclude target column
        
        # Generate predictions
        for day in range(days):
            # Reshape for model input
            input_sequence = current_sequence.reshape(1, sequence_length, -1)
            
            # Make prediction
            pred_scaled = self.model.predict(input_sequence)[0]
            
            # Inverse transform prediction
            dummy = np.zeros((1, len(self.data_collector.feature_columns)))
            dummy[0, -1] = pred_scaled
            pred_actual = self.scaler.inverse_transform(dummy)[0, -1]
            
            predictions.append(pred_actual)
            
            # Update sequence for next prediction
            # Create new row with predicted price and estimated other features
            new_row = np.zeros(current_sequence.shape[1] + 1)
            new_row[:-1] = current_sequence[-1]  # Copy last features
            new_row[-1] = pred_scaled  # Add predicted price
            
            # Update current sequence
            current_sequence = np.vstack([current_sequence[1:], new_row[:-1]])
        
        # Create prediction dataframe
        last_date = processed_data.index[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=days,
            freq='D'
        )
        
        prediction_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': predictions
        })
        
        self.predictions = prediction_df
        print(f"Generated {days} predictions for {symbol}")
        
        return prediction_df
    
    def predict_with_confidence(self, symbol, days=30, n_simulations=100):
        """
        Predict with confidence intervals using Monte Carlo simulation.
        
        Args:
            symbol (str): Stock symbol
            days (int): Number of days to predict
            n_simulations (int): Number of Monte Carlo simulations
            
        Returns:
            pd.DataFrame: Predictions with confidence intervals
        """
        print(f"Generating predictions with confidence intervals for {symbol}...")
        
        # Get base predictions
        base_predictions = self.predict_future(symbol, days)
        
        # Monte Carlo simulations
        all_predictions = []
        
        for sim in range(n_simulations):
            # Add noise to the model inputs
            raw_data = self.data_collector.fetch_stock_data(symbol, period="1y")
            data_with_indicators = self.data_collector.add_technical_indicators(raw_data)
            processed_data = self.data_collector.prepare_features(data_with_indicators)
            
            # Add small random noise
            noise_factor = 0.01
            noisy_data = processed_data.copy()
            for col in noisy_data.columns:
                if col != 'Close':
                    noise = np.random.normal(0, noise_factor * noisy_data[col].std(), len(noisy_data))
                    noisy_data[col] += noise
            
            # Make predictions with noisy data
            try:
                scaled_data = self.scaler.transform(noisy_data.values)
                sequence_length = MODEL_CONFIG['sequence_length']
                
                predictions = []
                current_sequence = scaled_data[-sequence_length:, :-1]
                
                for day in range(days):
                    input_sequence = current_sequence.reshape(1, sequence_length, -1)
                    pred_scaled = self.model.predict(input_sequence)[0]
                    
                    dummy = np.zeros((1, len(self.data_collector.feature_columns)))
                    dummy[0, -1] = pred_scaled
                    pred_actual = self.scaler.inverse_transform(dummy)[0, -1]
                    
                    predictions.append(pred_actual)
                    
                    new_row = np.zeros(current_sequence.shape[1] + 1)
                    new_row[:-1] = current_sequence[-1]
                    new_row[-1] = pred_scaled
                    current_sequence = np.vstack([current_sequence[1:], new_row[:-1]])
                
                all_predictions.append(predictions)
                
            except Exception as e:
                print(f"Simulation {sim} failed: {str(e)}")
                continue
        
        # Calculate confidence intervals
        all_predictions = np.array(all_predictions)
        
        confidence_level = PREDICTION_CONFIG['confidence_interval']
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100
        
        prediction_df = base_predictions.copy()
        prediction_df['Lower_CI'] = np.percentile(all_predictions, lower_percentile, axis=0)
        prediction_df['Upper_CI'] = np.percentile(all_predictions, upper_percentile, axis=0)
        prediction_df['Std'] = np.std(all_predictions, axis=0)
        
        return prediction_df
    
    def plot_predictions(self, symbol=None, days_back=100, save_path=None):
        """
        Plot historical data and predictions.
        
        Args:
            symbol (str): Stock symbol (optional if already set)
            days_back (int): Number of historical days to show
            save_path (str): Path to save the plot
        """
        if symbol:
            self.symbol = symbol
        
        if self.symbol is None:
            raise ValueError("Symbol must be provided or set")
        
        if self.predictions is None:
            print("No predictions available. Making predictions first...")
            self.predict_future(self.symbol)
        
        # Get historical data
        historical_data = self.data_collector.fetch_stock_data(self.symbol, period="1y")
        if historical_data is None:
            raise ValueError(f"Failed to fetch historical data for {self.symbol}")
        
        # Limit historical data
        historical_data = historical_data.tail(days_back)
        
        # Create plot
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(f'{self.symbol} Stock Price Prediction', 'Volume'),
            vertical_spacing=0.1,
            row_heights=[0.7, 0.3]
        )
        
        # Historical prices
        fig.add_trace(
            go.Scatter(
                x=historical_data.index,
                y=historical_data['Close'],
                mode='lines',
                name='Historical Price',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Predictions
        fig.add_trace(
            go.Scatter(
                x=self.predictions['Date'],
                y=self.predictions['Predicted_Price'],
                mode='lines+markers',
                name='Predicted Price',
                line=dict(color='red', width=2, dash='dash'),
                marker=dict(size=4)
            ),
            row=1, col=1
        )
        
        # Confidence intervals if available
        if 'Lower_CI' in self.predictions.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.predictions['Date'],
                    y=self.predictions['Upper_CI'],
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.predictions['Date'],
                    y=self.predictions['Lower_CI'],
                    mode='lines',
                    line=dict(width=0),
                    fillcolor='rgba(255, 0, 0, 0.2)',
                    fill='tonexty',
                    name='Confidence Interval',
                    hoverinfo='skip'
                ),
                row=1, col=1
            )
        
        # Volume
        fig.add_trace(
            go.Bar(
                x=historical_data.index,
                y=historical_data['Volume'],
                name='Volume',
                marker_color='lightblue',
                opacity=0.7
            ),
            row=2, col=1
        )
        
        # Update layout
        fig.update_layout(
            title=f'{self.symbol} Stock Price Prediction',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            height=800,
            showlegend=True,
            hovermode='x unified'
        )
        
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        
        if save_path:
            fig.write_html(save_path)
            print(f"Plot saved to {save_path}")
        
        fig.show()
    
    def plot_technical_analysis(self, symbol, period="6mo"):
        """
        Plot technical analysis indicators.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
        """
        # Get data with indicators
        raw_data = self.data_collector.fetch_stock_data(symbol, period)
        data_with_indicators = self.data_collector.add_technical_indicators(raw_data)
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=(
                f'{symbol} Price with Moving Averages',
                'RSI',
                'MACD',
                'Bollinger Bands'
            ),
            vertical_spacing=0.08,
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # Price and Moving Averages
        fig.add_trace(
            go.Scatter(
                x=data_with_indicators.index,
                y=data_with_indicators['Close'],
                mode='lines',
                name='Close Price',
                line=dict(color='black', width=2)
            ),
            row=1, col=1
        )
        
        # Moving averages
        colors = ['blue', 'green', 'orange', 'purple']
        for i, period in enumerate([5, 10, 20, 50]):
            if f'SMA_{period}' in data_with_indicators.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data_with_indicators.index,
                        y=data_with_indicators[f'SMA_{period}'],
                        mode='lines',
                        name=f'SMA {period}',
                        line=dict(color=colors[i % len(colors)], width=1)
                    ),
                    row=1, col=1
                )
        
        # RSI
        if 'RSI' in data_with_indicators.columns:
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['RSI'],
                    mode='lines',
                    name='RSI',
                    line=dict(color='purple', width=2)
                ),
                row=2, col=1
            )
            
            # RSI levels
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # MACD
        if 'MACD' in data_with_indicators.columns:
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['MACD'],
                    mode='lines',
                    name='MACD',
                    line=dict(color='blue', width=2)
                ),
                row=3, col=1
            )
            
            if 'MACD_Signal' in data_with_indicators.columns:
                fig.add_trace(
                    go.Scatter(
                        x=data_with_indicators.index,
                        y=data_with_indicators['MACD_Signal'],
                        mode='lines',
                        name='MACD Signal',
                        line=dict(color='red', width=2)
                    ),
                    row=3, col=1
                )
            
            if 'MACD_Histogram' in data_with_indicators.columns:
                fig.add_trace(
                    go.Bar(
                        x=data_with_indicators.index,
                        y=data_with_indicators['MACD_Histogram'],
                        name='MACD Histogram',
                        marker_color='gray',
                        opacity=0.7
                    ),
                    row=3, col=1
                )
        
        # Bollinger Bands
        if all(col in data_with_indicators.columns for col in ['BB_Upper', 'BB_Lower', 'BB_Middle']):
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['Close'],
                    mode='lines',
                    name='Close Price',
                    line=dict(color='black', width=2)
                ),
                row=4, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['BB_Upper'],
                    mode='lines',
                    name='BB Upper',
                    line=dict(color='red', width=1)
                ),
                row=4, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['BB_Lower'],
                    mode='lines',
                    name='BB Lower',
                    line=dict(color='red', width=1),
                    fill='tonexty',
                    fillcolor='rgba(255, 0, 0, 0.1)'
                ),
                row=4, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=data_with_indicators.index,
                    y=data_with_indicators['BB_Middle'],
                    mode='lines',
                    name='BB Middle',
                    line=dict(color='blue', width=1, dash='dash')
                ),
                row=4, col=1
            )
        
        # Update layout
        fig.update_layout(
            title=f'{symbol} Technical Analysis',
            height=1200,
            showlegend=True
        )
        
        fig.show()
    
    def generate_trading_signals(self, symbol, period="1y"):
        """
        Generate trading signals based on predictions and technical indicators.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            
        Returns:
            pd.DataFrame: Trading signals
        """
        # Get data with indicators
        raw_data = self.data_collector.fetch_stock_data(symbol, period)
        data_with_indicators = self.data_collector.add_technical_indicators(raw_data)
        
        # Initialize signals
        signals = pd.DataFrame(index=data_with_indicators.index)
        signals['Price'] = data_with_indicators['Close']
        signals['Signal'] = 0  # 0: Hold, 1: Buy, -1: Sell
        signals['Position'] = 0  # Current position
        
        # Generate signals based on multiple indicators
        conditions = []
        
        # Moving Average Crossover
        if 'SMA_10' in data_with_indicators.columns and 'SMA_20' in data_with_indicators.columns:
            ma_signal = np.where(
                data_with_indicators['SMA_10'] > data_with_indicators['SMA_20'], 1, -1
            )
            conditions.append(ma_signal)
        
        # RSI signals
        if 'RSI' in data_with_indicators.columns:
            rsi_signal = np.where(
                data_with_indicators['RSI'] < 30, 1,  # Oversold - Buy
                np.where(data_with_indicators['RSI'] > 70, -1, 0)  # Overbought - Sell
            )
            conditions.append(rsi_signal)
        
        # MACD signals
        if 'MACD' in data_with_indicators.columns and 'MACD_Signal' in data_with_indicators.columns:
            macd_signal = np.where(
                data_with_indicators['MACD'] > data_with_indicators['MACD_Signal'], 1, -1
            )
            conditions.append(macd_signal)
        
        # Combine signals (majority vote)
        if conditions:
            combined_signal = np.array(conditions).mean(axis=0)
            signals['Signal'] = np.where(combined_signal > 0.3, 1,
                                       np.where(combined_signal < -0.3, -1, 0))
        
        # Calculate positions
        signals['Position'] = signals['Signal'].replace(to_replace=0, method='ffill')
        signals['Position'] = signals['Position'].fillna(0)
        
        # Calculate returns
        signals['Returns'] = data_with_indicators['Close'].pct_change()
        signals['Strategy_Returns'] = signals['Position'].shift(1) * signals['Returns']
        signals['Cumulative_Returns'] = (1 + signals['Returns']).cumprod()
        signals['Cumulative_Strategy_Returns'] = (1 + signals['Strategy_Returns']).cumprod()
        
        return signals
    
    def backtest_strategy(self, signals, initial_capital=10000):
        """
        Backtest trading strategy.
        
        Args:
            signals (pd.DataFrame): Trading signals
            initial_capital (float): Initial capital
            
        Returns:
            dict: Backtest results
        """
        # Calculate portfolio value
        portfolio = pd.DataFrame(index=signals.index)
        portfolio['Price'] = signals['Price']
        portfolio['Signal'] = signals['Signal']
        portfolio['Position'] = signals['Position']
        
        # Calculate shares and cash
        portfolio['Shares'] = 0
        portfolio['Cash'] = initial_capital
        portfolio['Total'] = initial_capital
        
        shares = 0
        cash = initial_capital
        
        for i in range(1, len(portfolio)):
            current_price = portfolio['Price'].iloc[i]
            signal = portfolio['Signal'].iloc[i]
            
            if signal == 1 and shares == 0:  # Buy
                shares = cash // current_price
                cash = cash - (shares * current_price)
            elif signal == -1 and shares > 0:  # Sell
                cash = cash + (shares * current_price)
                shares = 0
            
            portfolio['Shares'].iloc[i] = shares
            portfolio['Cash'].iloc[i] = cash
            portfolio['Total'].iloc[i] = cash + (shares * current_price)
        
        # Calculate performance metrics
        total_return = (portfolio['Total'].iloc[-1] - initial_capital) / initial_capital
        buy_hold_return = (portfolio['Price'].iloc[-1] - portfolio['Price'].iloc[0]) / portfolio['Price'].iloc[0]
        
        # Calculate Sharpe ratio
        strategy_returns = portfolio['Total'].pct_change().dropna()
        sharpe_ratio = strategy_returns.mean() / strategy_returns.std() * np.sqrt(252) if strategy_returns.std() > 0 else 0
        
        # Maximum drawdown
        rolling_max = portfolio['Total'].expanding().max()
        drawdown = (portfolio['Total'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        results = {
            'total_return': total_return,
            'buy_hold_return': buy_hold_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': portfolio['Total'].iloc[-1],
            'portfolio': portfolio
        }
        
        return results
