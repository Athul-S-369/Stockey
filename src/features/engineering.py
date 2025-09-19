"""
Feature engineering pipeline for trading signals.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import talib
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

from src.utils.logging import get_logger
from src.utils.exceptions import FeatureException, DataValidationException
from src.utils.types import MarketData, TimeFrame
from config.settings import get_settings


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    lookback_periods: List[int] = None
    technical_indicators: List[str] = None
    price_features: List[str] = None
    volume_features: List[str] = None
    volatility_features: List[str] = None
    momentum_features: List[str] = None
    
    def __post_init__(self):
        if self.lookback_periods is None:
            self.lookback_periods = [5, 10, 20, 50, 100, 200]
        if self.technical_indicators is None:
            self.technical_indicators = [
                'SMA', 'EMA', 'RSI', 'MACD', 'BBANDS', 'STOCH', 
                'ADX', 'CCI', 'WILLR', 'MOM', 'ROC', 'TRIX'
            ]
        if self.price_features is None:
            self.price_features = ['returns', 'log_returns', 'price_change', 'gap']
        if self.volume_features is None:
            self.volume_features = ['volume_ratio', 'volume_sma', 'volume_std']
        if self.volatility_features is None:
            self.volatility_features = ['volatility', 'atr', 'bb_width', 'bb_position']
        if self.momentum_features is None:
            self.momentum_features = ['momentum', 'roc', 'rsi', 'macd_signal']


class FeatureEngineer:
    """Main feature engineering class."""
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.logger = get_logger("features.engineering")
        self.settings = get_settings()
        self.scalers = {}
        self.feature_names = []
        
    def create_features(self, data: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Create comprehensive feature set from market data."""
        try:
            if data.empty:
                raise FeatureException(f"No data provided for {symbol}")
            
            # Ensure data is sorted by timestamp
            data = data.sort_values('timestamp').reset_index(drop=True)
            
            # Create base features
            features_df = self._create_base_features(data)
            
            # Create technical indicators
            features_df = self._create_technical_indicators(features_df)
            
            # Create price-based features
            features_df = self._create_price_features(features_df)
            
            # Create volume-based features
            features_df = self._create_volume_features(features_df)
            
            # Create volatility features
            features_df = self._create_volatility_features(features_df)
            
            # Create momentum features
            features_df = self._create_momentum_features(features_df)
            
            # Create microstructure features
            features_df = self._create_microstructure_features(features_df)
            
            # Create time-based features
            features_df = self._create_time_features(features_df)
            
            # Create cross-sectional features
            features_df = self._create_cross_sectional_features(features_df)
            
            # Clean and validate features
            features_df = self._clean_features(features_df)
            
            self.logger.info(f"Created {len(features_df.columns)} features for {symbol}")
            return features_df
            
        except Exception as e:
            self.logger.error(f"Feature creation failed for {symbol}: {e}")
            raise FeatureException(f"Feature engineering error: {e}")
    
    def _create_base_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create base price and volume features."""
        df = data.copy()
        
        # Basic price features
        df['price'] = df['close']
        df['high_low_ratio'] = df['high'] / df['low']
        df['open_close_ratio'] = df['open'] / df['close']
        df['high_close_ratio'] = df['high'] / df['close']
        df['low_close_ratio'] = df['low'] / df['close']
        
        # Price ranges
        df['price_range'] = df['high'] - df['low']
        df['price_range_pct'] = df['price_range'] / df['close']
        
        # Volume features
        df['volume_log'] = np.log1p(df['volume'])
        
        return df
    
    def _create_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicators using TA-Lib."""
        df = data.copy()
        
        try:
            # Moving averages
            for period in self.config.lookback_periods:
                df[f'sma_{period}'] = talib.SMA(df['close'], timeperiod=period)
                df[f'ema_{period}'] = talib.EMA(df['close'], timeperiod=period)
            
            # RSI
            df['rsi'] = talib.RSI(df['close'], timeperiod=14)
            df['rsi_30'] = talib.RSI(df['close'], timeperiod=30)
            
            # MACD
            macd, macd_signal, macd_hist = talib.MACD(df['close'])
            df['macd'] = macd
            df['macd_signal'] = macd_signal
            df['macd_histogram'] = macd_hist
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = talib.BBANDS(df['close'])
            df['bb_upper'] = bb_upper
            df['bb_middle'] = bb_middle
            df['bb_lower'] = bb_lower
            df['bb_width'] = (bb_upper - bb_lower) / bb_middle
            df['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower)
            
            # Stochastic
            stoch_k, stoch_d = talib.STOCH(df['high'], df['low'], df['close'])
            df['stoch_k'] = stoch_k
            df['stoch_d'] = stoch_d
            
            # ADX
            df['adx'] = talib.ADX(df['high'], df['low'], df['close'])
            
            # CCI
            df['cci'] = talib.CCI(df['high'], df['low'], df['close'])
            
            # Williams %R
            df['willr'] = talib.WILLR(df['high'], df['low'], df['close'])
            
            # Momentum
            df['momentum'] = talib.MOM(df['close'])
            
            # Rate of Change
            df['roc'] = talib.ROC(df['close'])
            
            # TRIX
            df['trix'] = talib.TRIX(df['close'])
            
        except Exception as e:
            self.logger.warning(f"Technical indicator creation failed: {e}")
        
        return df
    
    def _create_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create price-based features."""
        df = data.copy()
        
        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Price changes
        df['price_change'] = df['close'] - df['open']
        df['price_change_pct'] = df['price_change'] / df['open']
        
        # Gap
        df['gap'] = df['open'] - df['close'].shift(1)
        df['gap_pct'] = df['gap'] / df['close'].shift(1)
        
        # Rolling returns
        for period in [5, 10, 20]:
            df[f'returns_{period}d'] = df['returns'].rolling(period).sum()
            df[f'volatility_{period}d'] = df['returns'].rolling(period).std()
        
        return df
    
    def _create_volume_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create volume-based features."""
        df = data.copy()
        
        # Volume ratios
        for period in self.config.lookback_periods:
            df[f'volume_sma_{period}'] = df['volume'].rolling(period).mean()
            df[f'volume_ratio_{period}'] = df['volume'] / df[f'volume_sma_{period}']
        
        # Volume volatility
        df['volume_volatility'] = df['volume'].rolling(20).std()
        
        # Price-volume relationship
        df['price_volume'] = df['close'] * df['volume']
        df['vwap'] = df['price_volume'].rolling(20).sum() / df['volume'].rolling(20).sum()
        df['price_vs_vwap'] = df['close'] / df['vwap']
        
        return df
    
    def _create_volatility_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create volatility-based features."""
        df = data.copy()
        
        # ATR (Average True Range)
        df['atr'] = talib.ATR(df['high'], df['low'], df['close'])
        df['atr_pct'] = df['atr'] / df['close']
        
        # Rolling volatility
        for period in [5, 10, 20, 50]:
            df[f'volatility_{period}d'] = df['returns'].rolling(period).std() * np.sqrt(252)
        
        # Volatility of volatility
        df['vol_of_vol'] = df['volatility_20d'].rolling(20).std()
        
        # Parkinson volatility
        df['parkinson_vol'] = np.sqrt(
            (1 / (4 * np.log(2))) * 
            (np.log(df['high'] / df['low']) ** 2).rolling(20).mean()
        ) * np.sqrt(252)
        
        return df
    
    def _create_momentum_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create momentum-based features."""
        df = data.copy()
        
        # Price momentum
        for period in [5, 10, 20, 50]:
            df[f'momentum_{period}d'] = df['close'] / df['close'].shift(period) - 1
        
        # Relative strength
        for period in [5, 10, 20]:
            df[f'rs_{period}d'] = df['close'].rolling(period).apply(
                lambda x: x.iloc[-1] / x.mean() - 1
            )
        
        # Acceleration
        df['acceleration'] = df['returns'].diff()
        
        return df
    
    def _create_microstructure_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create microstructure features."""
        df = data.copy()
        
        # Bid-ask spread (if available)
        if 'bid' in df.columns and 'ask' in df.columns:
            df['spread'] = df['ask'] - df['bid']
            df['spread_pct'] = df['spread'] / df['close']
            df['mid_price'] = (df['ask'] + df['bid']) / 2
            df['price_impact'] = abs(df['close'] - df['mid_price']) / df['mid_price']
        
        # Order flow imbalance (simplified)
        if 'bid_size' in df.columns and 'ask_size' in df.columns:
            df['order_flow_imbalance'] = (df['bid_size'] - df['ask_size']) / (df['bid_size'] + df['ask_size'])
        
        return df
    
    def _create_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features."""
        df = data.copy()
        
        # Extract time components
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['quarter'] = df['timestamp'].dt.quarter
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Market session indicators
        df['is_market_open'] = ((df['hour'] >= 9) & (df['hour'] < 16)).astype(int)
        df['is_premarket'] = ((df['hour'] >= 4) & (df['hour'] < 9)).astype(int)
        df['is_afterhours'] = ((df['hour'] >= 16) | (df['hour'] < 4)).astype(int)
        
        return df
    
    def _create_cross_sectional_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create cross-sectional features (relative to market/sector)."""
        df = data.copy()
        
        # These would typically require market/sector data
        # For now, we'll create relative features within the time series
        
        # Relative performance
        for period in [5, 10, 20]:
            market_return = df['returns'].rolling(period).mean()
            df[f'relative_performance_{period}d'] = df['returns'] - market_return
        
        return df
    
    def _clean_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate features."""
        df = data.copy()
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill missing values
        df = df.fillna(method='ffill')
        
        # Remove rows with all NaN values
        df = df.dropna(how='all')
        
        # Log feature names for reference
        self.feature_names = [col for col in df.columns if col not in ['timestamp', 'symbol']]
        
        return df
    
    def scale_features(self, data: pd.DataFrame, method: str = 'robust') -> pd.DataFrame:
        """Scale features for model input."""
        df = data.copy()
        
        feature_cols = [col for col in df.columns if col not in ['timestamp', 'symbol']]
        
        if method == 'robust':
            scaler = RobustScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            raise FeatureException(f"Unknown scaling method: {method}")
        
        # Fit scaler and transform features
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        
        # Store scaler for later use
        self.scalers[method] = scaler
        
        return df
    
    def create_feature_matrix(self, data: pd.DataFrame, lookback: int = 20) -> np.ndarray:
        """Create feature matrix for time series models."""
        feature_cols = [col for col in data.columns if col not in ['timestamp', 'symbol']]
        
        # Create sliding windows
        feature_matrix = []
        for i in range(lookback, len(data)):
            window = data[feature_cols].iloc[i-lookback:i].values
            feature_matrix.append(window.flatten())
        
        return np.array(feature_matrix)
    
    def get_feature_importance(self, model, feature_names: List[str]) -> Dict[str, float]:
        """Extract feature importance from trained model."""
        try:
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importance = np.abs(model.coef_[0])
            else:
                return {}
            
            return dict(zip(feature_names, importance))
        except Exception as e:
            self.logger.warning(f"Could not extract feature importance: {e}")
            return {}


class FeatureStore:
    """Feature store for serving features in real-time."""
    
    def __init__(self):
        self.logger = get_logger("features.store")
        self.settings = get_settings()
        self.feature_cache = {}
        self.feature_metadata = {}
    
    def store_features(self, symbol: str, features: pd.DataFrame, metadata: Dict[str, Any]):
        """Store computed features."""
        try:
            # Store features in cache
            self.feature_cache[symbol] = features.copy()
            
            # Store metadata
            self.feature_metadata[symbol] = {
                'last_updated': datetime.now(),
                'feature_count': len(features.columns),
                'row_count': len(features),
                'metadata': metadata
            }
            
            self.logger.info(f"Stored features for {symbol}: {len(features.columns)} features, {len(features)} rows")
            
        except Exception as e:
            self.logger.error(f"Failed to store features for {symbol}: {e}")
            raise FeatureException(f"Feature storage failed: {e}")
    
    def get_features(self, symbol: str, lookback_hours: int = 24) -> Optional[pd.DataFrame]:
        """Retrieve features for a symbol."""
        try:
            if symbol not in self.feature_cache:
                return None
            
            features = self.feature_cache[symbol].copy()
            
            # Filter by time if needed
            if lookback_hours > 0:
                cutoff_time = datetime.now() - timedelta(hours=lookback_hours)
                features = features[features['timestamp'] >= cutoff_time]
            
            return features
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve features for {symbol}: {e}")
            return None
    
    def get_latest_features(self, symbol: str) -> Optional[pd.Series]:
        """Get the latest feature vector for a symbol."""
        try:
            features = self.get_features(symbol, lookback_hours=1)
            if features is None or features.empty:
                return None
            
            return features.iloc[-1]
            
        except Exception as e:
            self.logger.error(f"Failed to get latest features for {symbol}: {e}")
            return None
    
    def list_available_symbols(self) -> List[str]:
        """List all symbols with available features."""
        return list(self.feature_cache.keys())
    
    def get_feature_metadata(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a symbol's features."""
        return self.feature_metadata.get(symbol)
    
    def cleanup_old_features(self, max_age_hours: int = 168):  # 1 week default
        """Clean up old features from cache."""
        try:
            cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
            
            symbols_to_remove = []
            for symbol, metadata in self.feature_metadata.items():
                if metadata['last_updated'] < cutoff_time:
                    symbols_to_remove.append(symbol)
            
            for symbol in symbols_to_remove:
                del self.feature_cache[symbol]
                del self.feature_metadata[symbol]
            
            if symbols_to_remove:
                self.logger.info(f"Cleaned up features for {len(symbols_to_remove)} symbols")
                
        except Exception as e:
            self.logger.error(f"Feature cleanup failed: {e}")
