"""
LSTM-based deep learning model for stock market prediction.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization, Attention
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import numpy as np
import os

from config import MODEL_CONFIG, MODEL_DIR


class StockPredictionModel:
    """LSTM-based model for stock price prediction."""
    
    def __init__(self, input_shape=None):
        """
        Initialize the model.
        
        Args:
            input_shape (tuple): Shape of input data (sequence_length, n_features)
        """
        self.model = None
        self.input_shape = input_shape
        self.history = None
        
    def build_lstm_model(self, input_shape):
        """
        Build LSTM model architecture.
        
        Args:
            input_shape (tuple): Shape of input data (sequence_length, n_features)
            
        Returns:
            tf.keras.Model: Compiled LSTM model
        """
        model = Sequential([
            # First LSTM layer
            LSTM(
                units=MODEL_CONFIG['lstm_units'][0],
                return_sequences=True,
                input_shape=input_shape,
                kernel_regularizer=l2(0.001)
            ),
            BatchNormalization(),
            Dropout(MODEL_CONFIG['dropout_rate']),
            
            # Second LSTM layer
            LSTM(
                units=MODEL_CONFIG['lstm_units'][1],
                return_sequences=True,
                kernel_regularizer=l2(0.001)
            ),
            BatchNormalization(),
            Dropout(MODEL_CONFIG['dropout_rate']),
            
            # Third LSTM layer
            LSTM(
                units=MODEL_CONFIG['lstm_units'][2],
                return_sequences=False,
                kernel_regularizer=l2(0.001)
            ),
            BatchNormalization(),
            Dropout(MODEL_CONFIG['dropout_rate']),
            
            # Dense layers
            Dense(MODEL_CONFIG['dense_units'], activation='relu', kernel_regularizer=l2(0.001)),
            Dropout(MODEL_CONFIG['dropout_rate']),
            Dense(12, activation='relu'),
            Dense(1, activation='linear')  # Linear activation for regression
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=MODEL_CONFIG['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        return model
    
    def build_attention_lstm_model(self, input_shape):
        """
        Build LSTM model with attention mechanism.
        
        Args:
            input_shape (tuple): Shape of input data (sequence_length, n_features)
            
        Returns:
            tf.keras.Model: Compiled LSTM model with attention
        """
        # Input layer
        inputs = Input(shape=input_shape)
        
        # LSTM layers
        lstm1 = LSTM(
            units=MODEL_CONFIG['lstm_units'][0],
            return_sequences=True,
            kernel_regularizer=l2(0.001)
        )(inputs)
        lstm1 = BatchNormalization()(lstm1)
        lstm1 = Dropout(MODEL_CONFIG['dropout_rate'])(lstm1)
        
        lstm2 = LSTM(
            units=MODEL_CONFIG['lstm_units'][1],
            return_sequences=True,
            kernel_regularizer=l2(0.001)
        )(lstm1)
        lstm2 = BatchNormalization()(lstm2)
        lstm2 = Dropout(MODEL_CONFIG['dropout_rate'])(lstm2)
        
        # Attention mechanism (simplified)
        attention_weights = Dense(1, activation='tanh')(lstm2)
        attention_weights = tf.nn.softmax(attention_weights, axis=1)
        context_vector = tf.reduce_sum(lstm2 * attention_weights, axis=1)
        
        # Dense layers
        dense1 = Dense(MODEL_CONFIG['dense_units'], activation='relu', kernel_regularizer=l2(0.001))(context_vector)
        dense1 = Dropout(MODEL_CONFIG['dropout_rate'])(dense1)
        dense2 = Dense(12, activation='relu')(dense1)
        outputs = Dense(1, activation='linear')(dense2)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        optimizer = Adam(learning_rate=MODEL_CONFIG['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        return model
    
    def build_ensemble_model(self, input_shape):
        """
        Build ensemble model combining multiple LSTM architectures.
        
        Args:
            input_shape (tuple): Shape of input data (sequence_length, n_features)
            
        Returns:
            tf.keras.Model: Compiled ensemble model
        """
        # Input layer
        inputs = Input(shape=input_shape)
        
        # First LSTM branch
        lstm_branch1 = LSTM(64, return_sequences=True)(inputs)
        lstm_branch1 = Dropout(0.2)(lstm_branch1)
        lstm_branch1 = LSTM(32, return_sequences=False)(lstm_branch1)
        lstm_branch1 = Dense(16, activation='relu')(lstm_branch1)
        
        # Second LSTM branch with different architecture
        lstm_branch2 = LSTM(128, return_sequences=True)(inputs)
        lstm_branch2 = Dropout(0.3)(lstm_branch2)
        lstm_branch2 = LSTM(64, return_sequences=True)(lstm_branch2)
        lstm_branch2 = LSTM(32, return_sequences=False)(lstm_branch2)
        lstm_branch2 = Dense(16, activation='relu')(lstm_branch2)
        
        # Combine branches
        combined = tf.keras.layers.concatenate([lstm_branch1, lstm_branch2])
        combined = Dense(32, activation='relu')(combined)
        combined = Dropout(0.2)(combined)
        outputs = Dense(1, activation='linear')(combined)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        optimizer = Adam(learning_rate=MODEL_CONFIG['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        return model
    
    def create_model(self, input_shape, model_type='lstm'):
        """
        Create and compile the model.
        
        Args:
            input_shape (tuple): Shape of input data (sequence_length, n_features)
            model_type (str): Type of model ('lstm', 'attention_lstm', 'ensemble')
            
        Returns:
            tf.keras.Model: Compiled model
        """
        self.input_shape = input_shape
        
        if model_type == 'lstm':
            self.model = self.build_lstm_model(input_shape)
        elif model_type == 'attention_lstm':
            self.model = self.build_attention_lstm_model(input_shape)
        elif model_type == 'ensemble':
            self.model = self.build_ensemble_model(input_shape)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        print(f"Created {model_type} model with input shape: {input_shape}")
        print(f"Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def get_callbacks(self, model_name):
        """
        Get training callbacks.
        
        Args:
            model_name (str): Name for saving the model
            
        Returns:
            list: List of Keras callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=MODEL_CONFIG['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=MODEL_CONFIG['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=os.path.join(MODEL_DIR, f'{model_name}_best.h5'),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, X_train, y_train, X_val=None, y_val=None, model_name='stock_model'):
        """
        Train the model.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training targets
            X_val (np.array): Validation features (optional)
            y_val (np.array): Validation targets (optional)
            model_name (str): Name for saving the model
            
        Returns:
            tf.keras.callbacks.History: Training history
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model first.")
        
        # Prepare validation data
        if X_val is None or y_val is None:
            validation_data = None
            validation_split = MODEL_CONFIG['validation_split']
        else:
            validation_data = (X_val, y_val)
            validation_split = 0
        
        # Get callbacks
        callbacks = self.get_callbacks(model_name)
        
        print("Starting model training...")
        print(f"Training samples: {len(X_train)}")
        if validation_data:
            print(f"Validation samples: {len(X_val)}")
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=MODEL_CONFIG['batch_size'],
            epochs=MODEL_CONFIG['epochs'],
            validation_data=validation_data,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        print("Training completed!")
        return self.history
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X (np.array): Input features
            
        Returns:
            np.array: Predictions
        """
        if self.model is None:
            raise ValueError("Model not created or loaded.")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model.
        
        Args:
            X_test (np.array): Test features
            y_test (np.array): Test targets
            
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not created or loaded.")
        
        # Get model evaluation
        loss, mae, mape = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Get predictions for additional metrics
        predictions = self.predict(X_test)
        
        # Calculate additional metrics
        mse = np.mean((y_test - predictions) ** 2)
        rmse = np.sqrt(mse)
        
        # Directional accuracy
        actual_direction = np.sign(np.diff(y_test))
        predicted_direction = np.sign(np.diff(predictions))
        directional_accuracy = np.mean(actual_direction == predicted_direction)
        
        metrics = {
            'loss': loss,
            'mae': mae,
            'mape': mape,
            'mse': mse,
            'rmse': rmse,
            'directional_accuracy': directional_accuracy
        }
        
        return metrics
    
    def save_model(self, filepath):
        """
        Save the model.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not created.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a saved model.
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def get_model_summary(self):
        """
        Get model summary.
        
        Returns:
            str: Model summary
        """
        if self.model is None:
            return "Model not created."
        
        return self.model.summary()


class ModelEnsemble:
    """Ensemble of multiple models for improved predictions."""
    
    def __init__(self):
        self.models = []
        self.weights = []
    
    def add_model(self, model, weight=1.0):
        """
        Add a model to the ensemble.
        
        Args:
            model (StockPredictionModel): Trained model
            weight (float): Weight for this model in ensemble
        """
        self.models.append(model)
        self.weights.append(weight)
    
    def predict(self, X):
        """
        Make ensemble predictions.
        
        Args:
            X (np.array): Input features
            
        Returns:
            np.array: Ensemble predictions
        """
        if not self.models:
            raise ValueError("No models in ensemble.")
        
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted average
        predictions = np.array(predictions)
        weights = np.array(self.weights) / np.sum(self.weights)
        
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        return ensemble_pred
