"""
Configuration management for the Stockey trading system.
"""
import os
from typing import Dict, Any, Optional
from pydantic import BaseSettings, Field
from pathlib import Path


class DatabaseConfig(BaseSettings):
    """Database configuration settings."""
    url: str = Field(default="postgresql://stockey:password@localhost:5432/stockey")
    redis_url: str = Field(default="redis://localhost:6379/0")
    influxdb_url: str = Field(default="http://localhost:8086")
    influxdb_token: str = Field(default="")
    influxdb_org: str = Field(default="stockey")
    influxdb_bucket: str = Field(default="trading_data")


class MarketDataConfig(BaseSettings):
    """Market data API configuration."""
    alpha_vantage_key: str = Field(default="")
    polygon_key: str = Field(default="")
    quandl_key: str = Field(default="")
    iex_key: str = Field(default="")
    
    # Data refresh intervals (seconds)
    tick_refresh: int = Field(default=1)
    ohlcv_refresh: int = Field(default=60)
    news_refresh: int = Field(default=300)


class BrokerConfig(BaseSettings):
    """Broker API configuration."""
    interactive_brokers_host: str = Field(default="127.0.0.1")
    interactive_brokers_port: int = Field(default=7497)
    interactive_brokers_client_id: int = Field(default=1)
    
    # Order execution settings
    order_timeout: int = Field(default=30)
    slippage_tolerance: float = Field(default=0.001)


class RiskConfig(BaseSettings):
    """Risk management configuration."""
    max_position_size: float = Field(default=1_000_000)
    max_daily_loss: float = Field(default=50_000)
    max_drawdown: float = Field(default=0.15)
    max_correlation: float = Field(default=0.7)
    max_concurrent_positions: int = Field(default=50)
    
    # Circuit breaker thresholds
    emergency_stop_loss: float = Field(default=0.05)  # 5% intraday loss
    position_size_warning: float = Field(default=0.8)  # 80% of max position


class ModelConfig(BaseSettings):
    """Model configuration settings."""
    registry_path: str = Field(default="./models")
    feature_store_path: str = Field(default="./features")
    backtest_data_path: str = Field(default="./data/backtest")
    
    # Model serving
    model_cache_size: int = Field(default=10)
    prediction_timeout: int = Field(default=5)


class MonitoringConfig(BaseSettings):
    """Monitoring and observability configuration."""
    prometheus_port: int = Field(default=9090)
    grafana_port: int = Field(default=3000)
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    
    # Alert thresholds
    latency_threshold_ms: int = Field(default=100)
    data_freshness_threshold_s: int = Field(default=60)


class SecurityConfig(BaseSettings):
    """Security configuration."""
    secret_key: str = Field(default="")
    jwt_secret: str = Field(default="")
    encryption_key: str = Field(default="")
    
    # Access control
    session_timeout: int = Field(default=3600)  # 1 hour
    max_login_attempts: int = Field(default=5)


class TradingConfig(BaseSettings):
    """Trading system configuration."""
    default_timeframe: str = Field(default="1m")
    trading_hours_start: str = Field(default="09:30")
    trading_hours_end: str = Field(default="16:00")
    timezone: str = Field(default="US/Eastern")
    
    # Human interface settings
    dashboard_port: int = Field(default=8501)
    api_port: int = Field(default=8000)
    websocket_port: int = Field(default=8001)


class Settings(BaseSettings):
    """Main application settings."""
    environment: str = Field(default="development")
    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")
    
    # Component configurations
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    market_data: MarketDataConfig = Field(default_factory=MarketDataConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    
    class Config:
        env_file = ".env"
        env_nested_delimiter = "_"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


def update_settings(**kwargs) -> None:
    """Update settings with new values."""
    global settings
    for key, value in kwargs.items():
        if hasattr(settings, key):
            setattr(settings, key, value)


# Environment-specific overrides
def load_environment_config(env: str) -> Dict[str, Any]:
    """Load environment-specific configuration."""
    config_files = {
        "development": "config/dev.yaml",
        "staging": "config/staging.yaml", 
        "production": "config/prod.yaml"
    }
    
    config_file = config_files.get(env, "config/dev.yaml")
    config_path = Path(config_file)
    
    if config_path.exists():
        # In a real implementation, you'd load YAML here
        return {}
    
    return {}
