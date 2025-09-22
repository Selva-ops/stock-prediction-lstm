"""
Main execution script for stock market prediction using deep learning.
"""

import argparse
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_collector import StockDataCollector
from src.model import StockPredictionModel
from src.trainer import ModelTrainer
from src.predictor import StockPredictor
from src.utils import ModelEvaluator, ReportGenerator
from config import DEFAULT_SYMBOLS, MODEL_DIR, PREDICTION_CONFIG


def train_model(args):
    """Train a new model."""
    print(f"Training model for {args.symbol}...")
    
    trainer = ModelTrainer()
    
    try:
        model, history, eval_results = trainer.train_model(
            symbol=args.symbol,
            period=args.period,
            model_type=args.model_type,
            save_model=True
        )
        
        print("\nTraining completed successfully!")
        print(f"Model saved in {MODEL_DIR}")
        
        # Plot training history if requested
        if args.plot:
            trainer.plot_training_history()
        
        return model, eval_results
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        return None, None


def make_predictions(args):
    """Make stock price predictions."""
    print(f"Making predictions for {args.symbol}...")
    
    predictor = StockPredictor()
    
    try:
        if args.model_path and args.scaler_path:
            # Load existing model
            predictor.load_model(args.model_path, args.scaler_path)
            predictions = predictor.predict_future(
                symbol=args.symbol,
                days=args.forecast_days
            )
        else:
            # Train new model and predict
            print("No model path provided. Training new model...")
            predictor.train(args.symbol, args.period, args.model_type)
            
            if args.confidence:
                predictions = predictor.predict_with_confidence(
                    symbol=args.symbol,
                    days=args.forecast_days
                )
            else:
                predictions = predictor.predict_future(
                    symbol=args.symbol,
                    days=args.forecast_days
                )
        
        print(f"\nPredictions for {args.symbol}:")
        print(predictions.head(10))
        
        # Plot predictions if requested
        if args.plot:
            predictor.plot_predictions(args.symbol)
        
        # Save predictions
        if args.save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{args.symbol}_predictions_{timestamp}.csv"
            predictions.to_csv(filename, index=False)
            print(f"Predictions saved to {filename}")
        
        return predictions
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return None


def evaluate_model(args):
    """Evaluate model performance."""
    print(f"Evaluating model for {args.symbol}...")
    
    try:
        # Load model and data
        predictor = StockPredictor()
        
        if args.model_path and args.scaler_path:
            predictor.load_model(args.model_path, args.scaler_path)
        else:
            print("Training new model for evaluation...")
            predictor.train(args.symbol, args.period, args.model_type)
        
        # Get test data
        data_collector = StockDataCollector()
        X_train, X_test, y_train, y_test, scaler = data_collector.preprocess_data(
            symbol=args.symbol,
            period=args.period
        )
        
        # Make predictions
        y_pred = predictor.model.predict(X_test)
        
        # Inverse transform predictions
        y_test_actual = data_collector.inverse_transform_predictions(y_test)
        y_pred_actual = data_collector.inverse_transform_predictions(y_pred)
        
        # Calculate metrics
        metrics = ModelEvaluator.calculate_metrics(y_test_actual, y_pred_actual)
        
        # Generate report
        report = ReportGenerator.generate_model_report(
            y_test_actual, y_pred_actual, f"{args.symbol} Model"
        )
        
        print(report)
        
        # Plot evaluation if requested
        if args.plot:
            ModelEvaluator.plot_predictions_vs_actual(
                y_test_actual, y_pred_actual, f"{args.symbol} Model Evaluation"
            )
            ModelEvaluator.plot_error_analysis(y_test_actual, y_pred_actual)
        
        return metrics
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        return None


def run_backtest(args):
    """Run trading strategy backtest."""
    print(f"Running backtest for {args.symbol}...")
    
    try:
        predictor = StockPredictor()
        
        # Generate trading signals
        signals = predictor.generate_trading_signals(args.symbol, args.period)
        
        # Run backtest
        backtest_results = predictor.backtest_strategy(signals, args.initial_capital)
        
        # Generate report
        returns = backtest_results['portfolio']['Total'].pct_change().dropna()
        prices = backtest_results['portfolio']['Total']
        
        report = ReportGenerator.generate_trading_report(
            returns, prices, f"{args.symbol} Strategy"
        )
        
        print(report)
        
        # Plot results if requested
        if args.plot:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10))
            
            # Portfolio value
            axes[0].plot(backtest_results['portfolio'].index, 
                        backtest_results['portfolio']['Total'], 
                        label='Strategy', linewidth=2)
            axes[0].plot(backtest_results['portfolio'].index,
                        backtest_results['portfolio']['Price'] / backtest_results['portfolio']['Price'].iloc[0] * args.initial_capital,
                        label='Buy & Hold', linewidth=2)
            axes[0].set_title(f'{args.symbol} Strategy Performance')
            axes[0].set_ylabel('Portfolio Value ($)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Signals
            buy_signals = backtest_results['portfolio'][backtest_results['portfolio']['Signal'] == 1]
            sell_signals = backtest_results['portfolio'][backtest_results['portfolio']['Signal'] == -1]
            
            axes[1].plot(backtest_results['portfolio'].index, 
                        backtest_results['portfolio']['Price'], 
                        label='Price', linewidth=2)
            axes[1].scatter(buy_signals.index, buy_signals['Price'], 
                          color='green', marker='^', s=100, label='Buy')
            axes[1].scatter(sell_signals.index, sell_signals['Price'], 
                          color='red', marker='v', s=100, label='Sell')
            axes[1].set_title(f'{args.symbol} Trading Signals')
            axes[1].set_xlabel('Date')
            axes[1].set_ylabel('Price ($)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        return backtest_results
        
    except Exception as e:
        print(f"Error during backtesting: {str(e)}")
        return None


def run_technical_analysis(args):
    """Run technical analysis visualization."""
    print(f"Running technical analysis for {args.symbol}...")
    
    try:
        predictor = StockPredictor()
        predictor.plot_technical_analysis(args.symbol, args.period)
        
    except Exception as e:
        print(f"Error during technical analysis: {str(e)}")


def cross_validate(args):
    """Run cross-validation."""
    print(f"Running cross-validation for {args.symbol}...")
    
    try:
        trainer = ModelTrainer()
        cv_results = trainer.cross_validate(
            symbol=args.symbol,
            period=args.period,
            n_splits=args.cv_folds,
            model_type=args.model_type
        )
        
        print("\nCross-validation completed!")
        return cv_results
        
    except Exception as e:
        print(f"Error during cross-validation: {str(e)}")
        return None


def hyperparameter_tuning(args):
    """Run hyperparameter tuning."""
    print(f"Running hyperparameter tuning for {args.symbol}...")
    
    try:
        trainer = ModelTrainer()
        tuning_results = trainer.hyperparameter_tuning(
            symbol=args.symbol,
            period=args.period
        )
        
        print("\nHyperparameter tuning completed!")
        print(f"Best parameters: {tuning_results['best_params']}")
        print(f"Best RMSE: {tuning_results['best_score']:.4f}")
        
        return tuning_results
        
    except Exception as e:
        print(f"Error during hyperparameter tuning: {str(e)}")
        return None


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Stock Market Prediction with Deep Learning')
    
    # Common arguments
    parser.add_argument('--symbol', type=str, default='AAPL', 
                       help='Stock symbol (default: AAPL)')
    parser.add_argument('--period', type=str, default='2y', 
                       help='Data period (default: 2y)')
    parser.add_argument('--model-type', type=str, default='lstm', 
                       choices=['lstm', 'attention_lstm', 'ensemble'],
                       help='Model type (default: lstm)')
    parser.add_argument('--plot', action='store_true', 
                       help='Show plots')
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new model')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--forecast-days', type=int, 
                               default=PREDICTION_CONFIG['default_forecast_days'],
                               help='Number of days to forecast')
    predict_parser.add_argument('--model-path', type=str, 
                               help='Path to saved model')
    predict_parser.add_argument('--scaler-path', type=str, 
                               help='Path to saved scaler')
    predict_parser.add_argument('--confidence', action='store_true', 
                               help='Generate confidence intervals')
    predict_parser.add_argument('--save', action='store_true', 
                               help='Save predictions to CSV')
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    evaluate_parser.add_argument('--model-path', type=str, 
                                help='Path to saved model')
    evaluate_parser.add_argument('--scaler-path', type=str, 
                                help='Path to saved scaler')
    
    # Backtest command
    backtest_parser = subparsers.add_parser('backtest', help='Run trading backtest')
    backtest_parser.add_argument('--initial-capital', type=float, default=10000,
                                help='Initial capital for backtesting')
    
    # Technical analysis command
    ta_parser = subparsers.add_parser('technical', help='Technical analysis')
    
    # Cross-validation command
    cv_parser = subparsers.add_parser('cross-validate', help='Cross-validation')
    cv_parser.add_argument('--cv-folds', type=int, default=5,
                          help='Number of CV folds')
    
    # Hyperparameter tuning command
    tune_parser = subparsers.add_parser('tune', help='Hyperparameter tuning')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run demo with sample data')
    
    args = parser.parse_args()
    
    # Handle no command
    if not args.command:
        parser.print_help()
        return
    
    # Execute commands
    if args.command == 'train':
        train_model(args)
    
    elif args.command == 'predict':
        make_predictions(args)
    
    elif args.command == 'evaluate':
        evaluate_model(args)
    
    elif args.command == 'backtest':
        run_backtest(args)
    
    elif args.command == 'technical':
        run_technical_analysis(args)
    
    elif args.command == 'cross-validate':
        cross_validate(args)
    
    elif args.command == 'tune':
        hyperparameter_tuning(args)
    
    elif args.command == 'demo':
        print("Running demo...")
        # Run a quick demo with Apple stock
        args.symbol = 'AAPL'
        args.period = '1y'
        args.model_type = 'lstm'
        args.forecast_days = 30
        args.plot = True
        
        print("1. Training model...")
        train_model(args)
        
        print("\n2. Making predictions...")
        make_predictions(args)
        
        print("\n3. Running evaluation...")
        evaluate_model(args)
        
        print("\nDemo completed!")


if __name__ == "__main__":
    main()
