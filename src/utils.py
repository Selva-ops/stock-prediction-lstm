"""
Utility functions for stock market prediction project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Comprehensive model evaluation utilities."""
    
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Basic regression metrics
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Directional Accuracy
        actual_direction = np.sign(np.diff(y_true))
        predicted_direction = np.sign(np.diff(y_pred))
        directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
        
        # Theil's U Statistic
        theil_u = np.sqrt(np.mean((y_pred - y_true) ** 2)) / np.sqrt(np.mean(y_true ** 2))
        
        # Maximum Error
        max_error = np.max(np.abs(y_true - y_pred))
        
        # Explained Variance Score
        explained_variance = 1 - np.var(y_true - y_pred) / np.var(y_true)
        
        return {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape,
            'Directional_Accuracy': directional_accuracy,
            'Theil_U': theil_u,
            'Max_Error': max_error,
            'Explained_Variance': explained_variance
        }
    
    @staticmethod
    def plot_predictions_vs_actual(y_true, y_pred, title="Predictions vs Actual", save_path=None):
        """
        Plot predictions against actual values.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            title (str): Plot title
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16)
        
        # Scatter plot
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, color='blue')
        axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Actual vs Predicted')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Time series plot
        axes[0, 1].plot(y_true, label='Actual', color='blue', linewidth=2)
        axes[0, 1].plot(y_pred, label='Predicted', color='red', linewidth=2, alpha=0.8)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Values')
        axes[0, 1].set_title('Time Series Comparison')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[1, 0].scatter(y_pred, residuals, alpha=0.6, color='green')
        axes[1, 0].axhline(y=0, color='red', linestyle='--')
        axes[1, 0].set_xlabel('Predicted Values')
        axes[1, 0].set_ylabel('Residuals')
        axes[1, 0].set_title('Residuals Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, color='purple', edgecolor='black')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_error_analysis(y_true, y_pred, save_path=None):
        """
        Plot comprehensive error analysis.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            save_path (str): Path to save the plot
        """
        errors = y_true - y_pred
        percentage_errors = (errors / y_true) * 100
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Error Analysis', fontsize=16)
        
        # Absolute errors over time
        axes[0, 0].plot(np.abs(errors), color='red', linewidth=2)
        axes[0, 0].set_title('Absolute Errors Over Time')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Absolute Error')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Percentage errors over time
        axes[0, 1].plot(percentage_errors, color='orange', linewidth=2)
        axes[0, 1].set_title('Percentage Errors Over Time')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Percentage Error (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Error distribution
        axes[0, 2].hist(errors, bins=30, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 2].set_title('Error Distribution')
        axes[0, 2].set_xlabel('Error')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Box plot of errors
        axes[1, 0].boxplot(errors)
        axes[1, 0].set_title('Error Box Plot')
        axes[1, 0].set_ylabel('Error')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(errors, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot (Normal Distribution)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Cumulative error
        cumulative_error = np.cumsum(np.abs(errors))
        axes[1, 2].plot(cumulative_error, color='purple', linewidth=2)
        axes[1, 2].set_title('Cumulative Absolute Error')
        axes[1, 2].set_xlabel('Time')
        axes[1, 2].set_ylabel('Cumulative Error')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Error analysis plot saved to {save_path}")
        
        plt.show()


class TradingMetrics:
    """Trading-specific evaluation metrics."""
    
    @staticmethod
    def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
        """
        Calculate Sharpe ratio.
        
        Args:
            returns (array-like): Portfolio returns
            risk_free_rate (float): Risk-free rate (annual)
            
        Returns:
            float: Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
    
    @staticmethod
    def calculate_max_drawdown(prices):
        """
        Calculate maximum drawdown.
        
        Args:
            prices (array-like): Price series
            
        Returns:
            float: Maximum drawdown
        """
        peak = np.maximum.accumulate(prices)
        drawdown = (prices - peak) / peak
        return np.min(drawdown)
    
    @staticmethod
    def calculate_calmar_ratio(returns, max_drawdown):
        """
        Calculate Calmar ratio.
        
        Args:
            returns (array-like): Portfolio returns
            max_drawdown (float): Maximum drawdown
            
        Returns:
            float: Calmar ratio
        """
        annual_return = np.mean(returns) * 252
        return annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
    
    @staticmethod
    def calculate_sortino_ratio(returns, risk_free_rate=0.02):
        """
        Calculate Sortino ratio.
        
        Args:
            returns (array-like): Portfolio returns
            risk_free_rate (float): Risk-free rate (annual)
            
        Returns:
            float: Sortino ratio
        """
        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        downside_deviation = np.std(downside_returns) if len(downside_returns) > 0 else 0
        
        return np.mean(excess_returns) / downside_deviation * np.sqrt(252) if downside_deviation != 0 else 0
    
    @staticmethod
    def calculate_win_rate(returns):
        """
        Calculate win rate (percentage of positive returns).
        
        Args:
            returns (array-like): Portfolio returns
            
        Returns:
            float: Win rate (0-1)
        """
        return np.sum(returns > 0) / len(returns)
    
    @staticmethod
    def calculate_profit_factor(returns):
        """
        Calculate profit factor (gross profit / gross loss).
        
        Args:
            returns (array-like): Portfolio returns
            
        Returns:
            float: Profit factor
        """
        gross_profit = np.sum(returns[returns > 0])
        gross_loss = abs(np.sum(returns[returns < 0]))
        
        return gross_profit / gross_loss if gross_loss != 0 else float('inf')


class DataUtils:
    """Data manipulation utilities."""
    
    @staticmethod
    def create_lagged_features(data, lags=[1, 2, 3, 5, 10]):
        """
        Create lagged features for time series data.
        
        Args:
            data (pd.DataFrame): Input data
            lags (list): List of lag periods
            
        Returns:
            pd.DataFrame: Data with lagged features
        """
        df = data.copy()
        
        for col in data.columns:
            for lag in lags:
                df[f'{col}_lag_{lag}'] = data[col].shift(lag)
        
        return df.dropna()
    
    @staticmethod
    def create_rolling_features(data, windows=[5, 10, 20, 50]):
        """
        Create rolling window features.
        
        Args:
            data (pd.DataFrame): Input data
            windows (list): List of window sizes
            
        Returns:
            pd.DataFrame: Data with rolling features
        """
        df = data.copy()
        
        for col in data.columns:
            for window in windows:
                df[f'{col}_rolling_mean_{window}'] = data[col].rolling(window).mean()
                df[f'{col}_rolling_std_{window}'] = data[col].rolling(window).std()
                df[f'{col}_rolling_min_{window}'] = data[col].rolling(window).min()
                df[f'{col}_rolling_max_{window}'] = data[col].rolling(window).max()
        
        return df.dropna()
    
    @staticmethod
    def detect_outliers(data, method='iqr', threshold=1.5):
        """
        Detect outliers in data.
        
        Args:
            data (array-like): Input data
            method (str): Method to use ('iqr', 'zscore')
            threshold (float): Threshold for outlier detection
            
        Returns:
            np.array: Boolean array indicating outliers
        """
        data = np.array(data)
        
        if method == 'iqr':
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = (data < lower_bound) | (data > upper_bound)
            
        elif method == 'zscore':
            z_scores = np.abs((data - np.mean(data)) / np.std(data))
            outliers = z_scores > threshold
            
        else:
            raise ValueError("Method must be 'iqr' or 'zscore'")
        
        return outliers
    
    @staticmethod
    def normalize_data(data, method='minmax'):
        """
        Normalize data using different methods.
        
        Args:
            data (array-like): Input data
            method (str): Normalization method ('minmax', 'zscore', 'robust')
            
        Returns:
            np.array: Normalized data
        """
        data = np.array(data)
        
        if method == 'minmax':
            return (data - np.min(data)) / (np.max(data) - np.min(data))
        
        elif method == 'zscore':
            return (data - np.mean(data)) / np.std(data)
        
        elif method == 'robust':
            median = np.median(data)
            mad = np.median(np.abs(data - median))
            return (data - median) / mad
        
        else:
            raise ValueError("Method must be 'minmax', 'zscore', or 'robust'")


class ReportGenerator:
    """Generate comprehensive evaluation reports."""
    
    @staticmethod
    def generate_model_report(y_true, y_pred, model_name="Stock Prediction Model"):
        """
        Generate a comprehensive model evaluation report.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            model_name (str): Name of the model
            
        Returns:
            str: Formatted report
        """
        metrics = ModelEvaluator.calculate_metrics(y_true, y_pred)
        
        report = f"""
{'='*60}
{model_name.upper()} - EVALUATION REPORT
{'='*60}

REGRESSION METRICS:
{'-'*30}
Mean Absolute Error (MAE):     {metrics['MAE']:.4f}
Mean Squared Error (MSE):      {metrics['MSE']:.4f}
Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f}
R-squared (R²):                {metrics['R2']:.4f}
Mean Absolute Percentage Error: {metrics['MAPE']:.2f}%

PREDICTION QUALITY:
{'-'*30}
Directional Accuracy:          {metrics['Directional_Accuracy']:.2f}%
Theil's U Statistic:          {metrics['Theil_U']:.4f}
Maximum Error:                {metrics['Max_Error']:.4f}
Explained Variance:           {metrics['Explained_Variance']:.4f}

INTERPRETATION:
{'-'*30}
"""
        
        # Add interpretations
        if metrics['R2'] > 0.8:
            report += "• Excellent model fit (R² > 0.8)\n"
        elif metrics['R2'] > 0.6:
            report += "• Good model fit (R² > 0.6)\n"
        elif metrics['R2'] > 0.4:
            report += "• Moderate model fit (R² > 0.4)\n"
        else:
            report += "• Poor model fit (R² < 0.4)\n"
        
        if metrics['MAPE'] < 5:
            report += "• Excellent prediction accuracy (MAPE < 5%)\n"
        elif metrics['MAPE'] < 10:
            report += "• Good prediction accuracy (MAPE < 10%)\n"
        elif metrics['MAPE'] < 20:
            report += "• Moderate prediction accuracy (MAPE < 20%)\n"
        else:
            report += "• Poor prediction accuracy (MAPE > 20%)\n"
        
        if metrics['Directional_Accuracy'] > 60:
            report += "• Good directional prediction (>60% accuracy)\n"
        elif metrics['Directional_Accuracy'] > 50:
            report += "• Moderate directional prediction (>50% accuracy)\n"
        else:
            report += "• Poor directional prediction (<50% accuracy)\n"
        
        report += f"\n{'='*60}\n"
        
        return report
    
    @staticmethod
    def generate_trading_report(returns, prices, strategy_name="Trading Strategy"):
        """
        Generate a comprehensive trading strategy report.
        
        Args:
            returns (array-like): Strategy returns
            prices (array-like): Portfolio values
            strategy_name (str): Name of the strategy
            
        Returns:
            str: Formatted report
        """
        returns = np.array(returns)
        prices = np.array(prices)
        
        # Calculate metrics
        total_return = (prices[-1] - prices[0]) / prices[0] * 100
        annual_return = np.mean(returns) * 252 * 100
        volatility = np.std(returns) * np.sqrt(252) * 100
        sharpe_ratio = TradingMetrics.calculate_sharpe_ratio(returns)
        max_drawdown = TradingMetrics.calculate_max_drawdown(prices) * 100
        calmar_ratio = TradingMetrics.calculate_calmar_ratio(returns, max_drawdown/100)
        sortino_ratio = TradingMetrics.calculate_sortino_ratio(returns)
        win_rate = TradingMetrics.calculate_win_rate(returns) * 100
        profit_factor = TradingMetrics.calculate_profit_factor(returns)
        
        report = f"""
{'='*60}
{strategy_name.upper()} - TRADING REPORT
{'='*60}

RETURN METRICS:
{'-'*30}
Total Return:                  {total_return:.2f}%
Annualized Return:            {annual_return:.2f}%
Volatility (Annual):          {volatility:.2f}%

RISK METRICS:
{'-'*30}
Maximum Drawdown:             {max_drawdown:.2f}%
Sharpe Ratio:                 {sharpe_ratio:.4f}
Sortino Ratio:                {sortino_ratio:.4f}
Calmar Ratio:                 {calmar_ratio:.4f}

TRADING METRICS:
{'-'*30}
Win Rate:                     {win_rate:.2f}%
Profit Factor:                {profit_factor:.4f}
Number of Trades:             {len(returns)}

PERFORMANCE ASSESSMENT:
{'-'*30}
"""
        
        # Add performance assessment
        if sharpe_ratio > 2:
            report += "• Excellent risk-adjusted returns (Sharpe > 2)\n"
        elif sharpe_ratio > 1:
            report += "• Good risk-adjusted returns (Sharpe > 1)\n"
        elif sharpe_ratio > 0.5:
            report += "• Moderate risk-adjusted returns (Sharpe > 0.5)\n"
        else:
            report += "• Poor risk-adjusted returns (Sharpe < 0.5)\n"
        
        if abs(max_drawdown) < 10:
            report += "• Low drawdown risk (<10%)\n"
        elif abs(max_drawdown) < 20:
            report += "• Moderate drawdown risk (<20%)\n"
        else:
            report += "• High drawdown risk (>20%)\n"
        
        if win_rate > 60:
            report += "• High win rate (>60%)\n"
        elif win_rate > 50:
            report += "• Moderate win rate (>50%)\n"
        else:
            report += "• Low win rate (<50%)\n"
        
        report += f"\n{'='*60}\n"
        
        return report
