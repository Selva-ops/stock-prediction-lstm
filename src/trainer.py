"""
Training and validation logic for stock prediction models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os
from datetime import datetime

from src.data_collector import StockDataCollector
from src.model import StockPredictionModel, ModelEnsemble
from config import MODEL_CONFIG, MODEL_DIR, PREPROCESSING_CONFIG


class ModelTrainer:
    """Handles model training and validation."""
    
    def __init__(self):
        self.data_collector = StockDataCollector()
        self.model = None
        self.training_history = None
        self.evaluation_results = None
        
    def prepare_data(self, symbol, period="2y"):
        """
        Prepare data for training.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            
        Returns:
            tuple: Training and testing data
        """
        print(f"Preparing data for {symbol}...")
        
        # Preprocess data
        result = self.data_collector.preprocess_data(
            symbol=symbol,
            period=period,
            sequence_length=MODEL_CONFIG['sequence_length']
        )
        
        if result[0] is None:
            raise ValueError(f"Failed to prepare data for {symbol}")
        
        X_train, X_test, y_train, y_test, scaler = result
        
        # Save scaler for later use
        scaler_path = os.path.join(MODEL_DIR, f'{symbol}_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
        
        return X_train, X_test, y_train, y_test, scaler
    
    def train_model(self, symbol, period="2y", model_type='lstm', save_model=True):
        """
        Train a model for a specific stock.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            model_type (str): Type of model to train
            save_model (bool): Whether to save the trained model
            
        Returns:
            tuple: (model, training_history, evaluation_results)
        """
        print(f"Training {model_type} model for {symbol}...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.prepare_data(symbol, period)
        
        # Create model
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = StockPredictionModel()
        self.model.create_model(input_shape, model_type)
        
        # Train model
        model_name = f'{symbol}_{model_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self.training_history = self.model.train(
            X_train, y_train, X_test, y_test, model_name
        )
        
        # Evaluate model
        self.evaluation_results = self.model.evaluate(X_test, y_test)
        
        print("\nTraining Results:")
        print("-" * 50)
        for metric, value in self.evaluation_results.items():
            print(f"{metric.upper()}: {value:.4f}")
        
        # Save model if requested
        if save_model:
            model_path = os.path.join(MODEL_DIR, f'{model_name}.h5')
            self.model.save_model(model_path)
        
        return self.model, self.training_history, self.evaluation_results
    
    def train_ensemble(self, symbol, period="2y", model_types=['lstm', 'attention_lstm']):
        """
        Train an ensemble of models.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            model_types (list): List of model types to include in ensemble
            
        Returns:
            ModelEnsemble: Trained ensemble model
        """
        print(f"Training ensemble model for {symbol}...")
        
        # Prepare data once
        X_train, X_test, y_train, y_test, scaler = self.prepare_data(symbol, period)
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        # Create ensemble
        ensemble = ModelEnsemble()
        
        # Train individual models
        for model_type in model_types:
            print(f"\nTraining {model_type} for ensemble...")
            
            # Create and train model
            model = StockPredictionModel()
            model.create_model(input_shape, model_type)
            
            model_name = f'{symbol}_{model_type}_ensemble_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
            model.train(X_train, y_train, X_test, y_test, model_name)
            
            # Evaluate model
            eval_results = model.evaluate(X_test, y_test)
            weight = 1.0 / eval_results['rmse']  # Weight inversely proportional to RMSE
            
            # Add to ensemble
            ensemble.add_model(model, weight)
            
            print(f"Added {model_type} to ensemble with weight {weight:.4f}")
        
        # Evaluate ensemble
        ensemble_predictions = ensemble.predict(X_test)
        ensemble_mae = mean_absolute_error(y_test, ensemble_predictions)
        ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_predictions))
        
        print(f"\nEnsemble Results:")
        print(f"MAE: {ensemble_mae:.4f}")
        print(f"RMSE: {ensemble_rmse:.4f}")
        
        return ensemble
    
    def cross_validate(self, symbol, period="5y", n_splits=5, model_type='lstm'):
        """
        Perform time series cross-validation.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            n_splits (int): Number of cross-validation splits
            model_type (str): Type of model to validate
            
        Returns:
            dict: Cross-validation results
        """
        print(f"Performing {n_splits}-fold cross-validation for {symbol}...")
        
        # Get data
        raw_data = self.data_collector.fetch_stock_data(symbol, period)
        if raw_data is None:
            raise ValueError(f"Failed to fetch data for {symbol}")
        
        # Add technical indicators
        data_with_indicators = self.data_collector.add_technical_indicators(raw_data)
        processed_data = self.data_collector.prepare_features(data_with_indicators)
        
        # Scale data
        scaled_data = self.data_collector.scaler.fit_transform(processed_data.values)
        
        # Create sequences
        X, y = self.data_collector.create_sequences(scaled_data, MODEL_CONFIG['sequence_length'])
        
        # Time series cross-validation
        cv_results = []
        fold_size = len(X) // n_splits
        
        for fold in range(n_splits):
            print(f"\nFold {fold + 1}/{n_splits}")
            
            # Define train and test indices for this fold
            test_start = fold * fold_size
            test_end = test_start + fold_size
            
            if fold == 0:
                # First fold: use all previous data for training
                train_end = test_start
                X_train = X[:train_end]
                y_train = y[:train_end]
            else:
                # Other folds: use expanding window
                X_train = X[:test_start]
                y_train = y[:test_start]
            
            X_test = X[test_start:test_end]
            y_test = y[test_start:test_end]
            
            if len(X_train) < MODEL_CONFIG['sequence_length']:
                print(f"Skipping fold {fold + 1}: insufficient training data")
                continue
            
            # Create and train model
            input_shape = (X_train.shape[1], X_train.shape[2])
            model = StockPredictionModel()
            model.create_model(input_shape, model_type)
            
            # Train with reduced epochs for CV
            original_epochs = MODEL_CONFIG['epochs']
            MODEL_CONFIG['epochs'] = max(20, original_epochs // 3)
            
            model.train(X_train, y_train)
            
            # Restore original epochs
            MODEL_CONFIG['epochs'] = original_epochs
            
            # Evaluate
            eval_results = model.evaluate(X_test, y_test)
            cv_results.append(eval_results)
            
            print(f"Fold {fold + 1} RMSE: {eval_results['rmse']:.4f}")
        
        # Calculate average results
        avg_results = {}
        for metric in cv_results[0].keys():
            avg_results[f'mean_{metric}'] = np.mean([r[metric] for r in cv_results])
            avg_results[f'std_{metric}'] = np.std([r[metric] for r in cv_results])
        
        print(f"\nCross-Validation Results:")
        print("-" * 50)
        for metric, value in avg_results.items():
            print(f"{metric.upper()}: {value:.4f}")
        
        return avg_results
    
    def plot_training_history(self, save_path=None):
        """
        Plot training history.
        
        Args:
            save_path (str): Path to save the plot
        """
        if self.training_history is None:
            print("No training history available.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Loss
        axes[0, 0].plot(self.training_history.history['loss'], label='Training Loss')
        if 'val_loss' in self.training_history.history:
            axes[0, 0].plot(self.training_history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # MAE
        axes[0, 1].plot(self.training_history.history['mae'], label='Training MAE')
        if 'val_mae' in self.training_history.history:
            axes[0, 1].plot(self.training_history.history['val_mae'], label='Validation MAE')
        axes[0, 1].set_title('Mean Absolute Error')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # MAPE
        axes[1, 0].plot(self.training_history.history['mape'], label='Training MAPE')
        if 'val_mape' in self.training_history.history:
            axes[1, 0].plot(self.training_history.history['val_mape'], label='Validation MAPE')
        axes[1, 0].set_title('Mean Absolute Percentage Error')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAPE')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning Rate (if available)
        if 'lr' in self.training_history.history:
            axes[1, 1].plot(self.training_history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def hyperparameter_tuning(self, symbol, period="2y", param_grid=None):
        """
        Perform hyperparameter tuning.
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            param_grid (dict): Parameter grid for tuning
            
        Returns:
            dict: Best parameters and results
        """
        if param_grid is None:
            param_grid = {
                'lstm_units': [[64, 32, 16], [128, 64, 32], [256, 128, 64]],
                'dropout_rate': [0.1, 0.2, 0.3],
                'learning_rate': [0.001, 0.0005, 0.0001],
                'batch_size': [16, 32, 64]
            }
        
        print(f"Starting hyperparameter tuning for {symbol}...")
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = self.prepare_data(symbol, period)
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        best_score = float('inf')
        best_params = {}
        results = []
        
        # Grid search
        import itertools
        param_combinations = list(itertools.product(*param_grid.values()))
        
        for i, params in enumerate(param_combinations):
            print(f"\nTesting combination {i+1}/{len(param_combinations)}")
            
            # Update config
            param_dict = dict(zip(param_grid.keys(), params))
            print(f"Parameters: {param_dict}")
            
            # Temporarily update config
            original_config = MODEL_CONFIG.copy()
            MODEL_CONFIG.update(param_dict)
            
            try:
                # Create and train model
                model = StockPredictionModel()
                model.create_model(input_shape, 'lstm')
                
                # Reduce epochs for tuning
                MODEL_CONFIG['epochs'] = 30
                model.train(X_train, y_train, X_test, y_test)
                
                # Evaluate
                eval_results = model.evaluate(X_test, y_test)
                score = eval_results['rmse']
                
                results.append({
                    'params': param_dict.copy(),
                    'score': score,
                    'results': eval_results
                })
                
                if score < best_score:
                    best_score = score
                    best_params = param_dict.copy()
                
                print(f"RMSE: {score:.4f}")
                
            except Exception as e:
                print(f"Error with parameters {param_dict}: {str(e)}")
            
            finally:
                # Restore original config
                MODEL_CONFIG.update(original_config)
        
        print(f"\nBest parameters: {best_params}")
        print(f"Best RMSE: {best_score:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }
