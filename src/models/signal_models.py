"""
Signal generation models for trading decisions.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.logging import get_logger, log_model_event
from src.utils.exceptions import ModelException, ModelTrainingException, ModelPredictionException
from src.utils.types import Signal, SignalType, ModelPrediction, MarketData
from config.settings import get_settings


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    model_type: str = "xgboost"
    lookback_periods: int = 20
    prediction_horizon: int = 5  # minutes
    target_threshold: float = 0.001  # 0.1% return threshold
    validation_split: float = 0.2
    test_split: float = 0.1
    random_state: int = 42
    
    # Model-specific parameters
    xgb_params: Dict[str, Any] = None
    lgb_params: Dict[str, Any] = None
    rf_params: Dict[str, Any] = None
    lr_params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.xgb_params is None:
            self.xgb_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': self.random_state
            }
        if self.lgb_params is None:
            self.lgb_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': self.random_state
            }
        if self.rf_params is None:
            self.rf_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': self.random_state
            }
        if self.lr_params is None:
            self.lr_params = {
                'random_state': self.random_state,
                'max_iter': 1000
            }


class BaseSignalModel:
    """Base class for signal generation models."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.logger = get_logger("models.signal")
        self.settings = get_settings()
        self.model = None
        self.feature_names = []
        self.is_trained = False
        self.training_metrics = {}
        
    def prepare_data(self, features: pd.DataFrame, target_col: str = 'target') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data with proper time series splits."""
        try:
            # Create target variable (future returns)
            features = features.copy()
            features[target_col] = self._create_target(features)
            
            # Remove rows with NaN targets
            features = features.dropna(subset=[target_col])
            
            if len(features) < 100:  # Minimum data requirement
                raise ModelTrainingException("Insufficient data for training")
            
            # Split features and target
            feature_cols = [col for col in features.columns if col not in ['timestamp', 'symbol', target_col]]
            X = features[feature_cols].values
            y = features[target_col].values
            
            # Store feature names
            self.feature_names = feature_cols
            
            self.logger.info(f"Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
            return X, y
            
        except Exception as e:
            self.logger.error(f"Data preparation failed: {e}")
            raise ModelTrainingException(f"Data preparation error: {e}")
    
    def _create_target(self, data: pd.DataFrame) -> pd.Series:
        """Create target variable for prediction."""
        # Forward-looking returns (avoid look-ahead bias)
        returns = data['close'].pct_change()
        
        # Create binary target based on threshold
        future_returns = returns.shift(-self.config.prediction_horizon)
        target = (future_returns > self.config.target_threshold).astype(int)
        
        return target
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the model."""
        raise NotImplementedError("Subclasses must implement train method")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ModelPredictionException("Model not trained")
        
        try:
            predictions = self.model.predict(X)
            return predictions
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            raise ModelPredictionException(f"Prediction error: {e}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ModelPredictionException("Model not trained")
        
        try:
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X)
                return probabilities
            else:
                # For models without predict_proba, use decision function
                if hasattr(self.model, 'decision_function'):
                    scores = self.model.decision_function(X)
                    # Convert to probabilities using sigmoid
                    probabilities = 1 / (1 + np.exp(-scores))
                    return np.column_stack([1 - probabilities, probabilities])
                else:
                    raise ModelPredictionException("Model does not support probability prediction")
        except Exception as e:
            self.logger.error(f"Probability prediction failed: {e}")
            raise ModelPredictionException(f"Probability prediction error: {e}")
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        try:
            predictions = self.predict(X)
            probabilities = self.predict_proba(X)
            
            # Calculate metrics
            accuracy = np.mean(predictions == y)
            auc_score = roc_auc_score(y, probabilities[:, 1])
            
            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y, predictions).ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics = {
                'accuracy': accuracy,
                'auc': auc_score,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'true_positives': tp,
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn
            }
            
            self.training_metrics = metrics
            self.logger.info(f"Model evaluation: {metrics}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {e}")
            raise ModelException(f"Evaluation error: {e}")
    
    def save_model(self, path: str) -> None:
        """Save trained model."""
        try:
            model_data = {
                'model': self.model,
                'config': self.config,
                'feature_names': self.feature_names,
                'training_metrics': self.training_metrics,
                'trained_at': datetime.now()
            }
            joblib.dump(model_data, path)
            self.logger.info(f"Model saved to {path}")
        except Exception as e:
            self.logger.error(f"Model save failed: {e}")
            raise ModelException(f"Model save error: {e}")
    
    def load_model(self, path: str) -> None:
        """Load trained model."""
        try:
            model_data = joblib.load(path)
            self.model = model_data['model']
            self.config = model_data['config']
            self.feature_names = model_data['feature_names']
            self.training_metrics = model_data['training_metrics']
            self.is_trained = True
            self.logger.info(f"Model loaded from {path}")
        except Exception as e:
            self.logger.error(f"Model load failed: {e}")
            raise ModelException(f"Model load error: {e}")


class XGBoostSignalModel(BaseSignalModel):
    """XGBoost-based signal model."""
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train XGBoost model."""
        try:
            # Split data for validation
            split_idx = int(len(X) * (1 - self.config.validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Create XGBoost model
            self.model = xgb.XGBClassifier(**self.config.xgb_params)
            
            # Train with early stopping
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=10,
                verbose=False
            )
            
            self.is_trained = True
            
            # Evaluate on validation set
            metrics = self.evaluate(X_val, y_val)
            
            log_model_event("MODEL_TRAINED", {
                'model_type': 'xgboost',
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"XGBoost training failed: {e}")
            raise ModelTrainingException(f"XGBoost training error: {e}")


class LightGBMSignalModel(BaseSignalModel):
    """LightGBM-based signal model."""
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train LightGBM model."""
        try:
            # Split data for validation
            split_idx = int(len(X) * (1 - self.config.validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Create LightGBM model
            self.model = lgb.LGBMClassifier(**self.config.lgb_params)
            
            # Train with early stopping
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
            )
            
            self.is_trained = True
            
            # Evaluate on validation set
            metrics = self.evaluate(X_val, y_val)
            
            log_model_event("MODEL_TRAINED", {
                'model_type': 'lightgbm',
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"LightGBM training failed: {e}")
            raise ModelTrainingException(f"LightGBM training error: {e}")


class RandomForestSignalModel(BaseSignalModel):
    """Random Forest-based signal model."""
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train Random Forest model."""
        try:
            # Split data for validation
            split_idx = int(len(X) * (1 - self.config.validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Create Random Forest model
            self.model = RandomForestClassifier(**self.config.rf_params)
            
            # Train model
            self.model.fit(X_train, y_train)
            
            self.is_trained = True
            
            # Evaluate on validation set
            metrics = self.evaluate(X_val, y_val)
            
            log_model_event("MODEL_TRAINED", {
                'model_type': 'random_forest',
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Random Forest training failed: {e}")
            raise ModelTrainingException(f"Random Forest training error: {e}")


class LogisticRegressionSignalModel(BaseSignalModel):
    """Logistic Regression-based signal model."""
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train Logistic Regression model."""
        try:
            # Split data for validation
            split_idx = int(len(X) * (1 - self.config.validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Create Logistic Regression model
            self.model = LogisticRegression(**self.config.lr_params)
            
            # Train model
            self.model.fit(X_train, y_train)
            
            self.is_trained = True
            
            # Evaluate on validation set
            metrics = self.evaluate(X_val, y_val)
            
            log_model_event("MODEL_TRAINED", {
                'model_type': 'logistic_regression',
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Logistic Regression training failed: {e}")
            raise ModelTrainingException(f"Logistic Regression training error: {e}")


class LSTMSignalModel(BaseSignalModel):
    """LSTM-based signal model for time series prediction."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = None
        
    def prepare_sequence_data(self, features: pd.DataFrame, target_col: str = 'target') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequence data for LSTM."""
        try:
            # Create target variable
            features = features.copy()
            features[target_col] = self._create_target(features)
            features = features.dropna(subset=[target_col])
            
            if len(features) < 100:
                raise ModelTrainingException("Insufficient data for training")
            
            # Get feature columns
            feature_cols = [col for col in features.columns if col not in ['timestamp', 'symbol', target_col]]
            X = features[feature_cols].values
            y = features[target_col].values
            
            # Create sequences
            X_seq, y_seq = [], []
            for i in range(self.config.lookback_periods, len(X)):
                X_seq.append(X[i-self.config.lookback_periods:i])
                y_seq.append(y[i])
            
            X_seq = np.array(X_seq)
            y_seq = np.array(y_seq)
            
            self.feature_names = feature_cols
            
            self.logger.info(f"Prepared sequence data: {X_seq.shape[0]} sequences, {X_seq.shape[1]} timesteps, {X_seq.shape[2]} features")
            return X_seq, y_seq
            
        except Exception as e:
            self.logger.error(f"Sequence data preparation failed: {e}")
            raise ModelTrainingException(f"Sequence data preparation error: {e}")
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train LSTM model."""
        try:
            # Split data
            split_idx = int(len(X) * (1 - self.config.validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            y_train_tensor = torch.LongTensor(y_train).to(self.device)
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.LongTensor(y_val).to(self.device)
            
            # Create model
            input_size = X_train.shape[2]
            self.model = LSTMModel(input_size, hidden_size=64, num_layers=2, dropout=0.2).to(self.device)
            
            # Training setup
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            
            # Training loop
            self.model.train()
            for epoch in range(50):  # Adjust as needed
                optimizer.zero_grad()
                outputs = self.model(X_train_tensor)
                loss = criterion(outputs, y_train_tensor)
                loss.backward()
                optimizer.step()
                
                if epoch % 10 == 0:
                    self.logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
            
            self.is_trained = True
            
            # Evaluate
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_predictions = torch.argmax(val_outputs, dim=1).cpu().numpy()
                val_probabilities = torch.softmax(val_outputs, dim=1).cpu().numpy()
            
            # Calculate metrics
            accuracy = np.mean(val_predictions == y_val)
            auc_score = roc_auc_score(y_val, val_probabilities[:, 1])
            
            metrics = {
                'accuracy': accuracy,
                'auc': auc_score,
                'training_samples': len(X_train),
                'validation_samples': len(X_val)
            }
            
            log_model_event("MODEL_TRAINED", {
                'model_type': 'lstm',
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"LSTM training failed: {e}")
            raise ModelTrainingException(f"LSTM training error: {e}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with LSTM."""
        if not self.is_trained:
            raise ModelPredictionException("Model not trained")
        
        try:
            self.model.eval()
            X_tensor = torch.FloatTensor(X).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(X_tensor)
                predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            
            return predictions
        except Exception as e:
            self.logger.error(f"LSTM prediction failed: {e}")
            raise ModelPredictionException(f"LSTM prediction error: {e}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities with LSTM."""
        if not self.is_trained:
            raise ModelPredictionException("Model not trained")
        
        try:
            self.model.eval()
            X_tensor = torch.FloatTensor(X).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(X_tensor)
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            
            return probabilities
        except Exception as e:
            self.logger.error(f"LSTM probability prediction failed: {e}")
            raise ModelPredictionException(f"LSTM probability prediction error: {e}")


class LSTMModel(nn.Module):
    """LSTM neural network model."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 2)  # Binary classification
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class SignalGenerator:
    """Main signal generation orchestrator."""
    
    def __init__(self):
        self.logger = get_logger("models.signal_generator")
        self.models = {}
        self.settings = get_settings()
    
    def create_model(self, model_type: str, config: ModelConfig) -> BaseSignalModel:
        """Create a signal model instance."""
        model_classes = {
            'xgboost': XGBoostSignalModel,
            'lightgbm': LightGBMSignalModel,
            'random_forest': RandomForestSignalModel,
            'logistic_regression': LogisticRegressionSignalModel,
            'lstm': LSTMSignalModel
        }
        
        if model_type not in model_classes:
            raise ModelException(f"Unknown model type: {model_type}")
        
        return model_classes[model_type](config)
    
    def train_model(self, symbol: str, features: pd.DataFrame, model_type: str = "xgboost") -> Dict[str, float]:
        """Train a signal model for a symbol."""
        try:
            config = ModelConfig(model_type=model_type)
            model = self.create_model(model_type, config)
            
            # Prepare data
            if model_type == 'lstm':
                X, y = model.prepare_sequence_data(features)
            else:
                X, y = model.prepare_data(features)
            
            # Train model
            metrics = model.train(X, y)
            
            # Store model
            self.models[symbol] = model
            
            log_model_event("SIGNAL_MODEL_TRAINED", {
                'symbol': symbol,
                'model_type': model_type,
                'metrics': metrics
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Signal model training failed for {symbol}: {e}")
            raise ModelTrainingException(f"Signal model training error: {e}")
    
    def generate_signal(self, symbol: str, features: pd.Series) -> Optional[Signal]:
        """Generate trading signal for a symbol."""
        try:
            if symbol not in self.models:
                self.logger.warning(f"No trained model found for {symbol}")
                return None
            
            model = self.models[symbol]
            
            # Prepare feature vector
            feature_vector = features[self.feature_names].values.reshape(1, -1)
            
            # Make prediction
            if isinstance(model, LSTMSignalModel):
                # For LSTM, we need sequence data
                # This is simplified - in practice, you'd maintain a rolling window
                feature_vector = feature_vector.reshape(1, 1, -1)
            
            probabilities = model.predict_proba(feature_vector)
            prediction = model.predict(feature_vector)
            
            # Determine signal type and confidence
            confidence = float(probabilities[0][1])  # Probability of positive class
            signal_type = SignalType.LONG if prediction[0] == 1 else SignalType.SHORT
            
            # Create signal
            signal = Signal(
                id=f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                symbol=symbol,
                signal_type=signal_type,
                confidence=confidence,
                strength=abs(confidence - 0.5) * 2,  # Convert to 0-1 strength
                time_horizon=model.config.prediction_horizon,
                model_id=f"{model_type}_{symbol}",
                features=features.to_dict()
            )
            
            log_model_event("SIGNAL_GENERATED", {
                'symbol': symbol,
                'signal_type': signal_type.value,
                'confidence': confidence,
                'strength': signal.strength
            })
            
            return signal
            
        except Exception as e:
            self.logger.error(f"Signal generation failed for {symbol}: {e}")
            return None
    
    def get_model_performance(self, symbol: str) -> Optional[Dict[str, float]]:
        """Get performance metrics for a model."""
        if symbol in self.models:
            return self.models[symbol].training_metrics
        return None
    
    def list_trained_models(self) -> List[str]:
        """List all symbols with trained models."""
        return list(self.models.keys())
