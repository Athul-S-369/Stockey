"""
Custom exceptions for the trading system.
"""


class StockeyException(Exception):
    """Base exception for all Stockey-related errors."""
    pass


class DataException(StockeyException):
    """Exception raised for data-related errors."""
    pass


class DataFeedException(DataException):
    """Exception raised when data feeds fail."""
    pass


class DataValidationException(DataException):
    """Exception raised when data validation fails."""
    pass


class ModelException(StockeyException):
    """Exception raised for model-related errors."""
    pass


class ModelPredictionException(ModelException):
    """Exception raised when model predictions fail."""
    pass


class ModelTrainingException(ModelException):
    """Exception raised when model training fails."""
    pass


class ExecutionException(StockeyException):
    """Exception raised for execution-related errors."""
    pass


class OrderException(ExecutionException):
    """Exception raised for order-related errors."""
    pass


class BrokerException(ExecutionException):
    """Exception raised for broker-related errors."""
    pass


class RiskException(StockeyException):
    """Exception raised for risk management errors."""
    pass


class RiskLimitException(RiskException):
    """Exception raised when risk limits are breached."""
    pass


class CircuitBreakerException(RiskException):
    """Exception raised when circuit breakers are triggered."""
    pass


class ConfigurationException(StockeyException):
    """Exception raised for configuration-related errors."""
    pass


class ValidationException(StockeyException):
    """Exception raised for validation errors."""
    pass


class AuthenticationException(StockeyException):
    """Exception raised for authentication errors."""
    pass


class AuthorizationException(StockeyException):
    """Exception raised for authorization errors."""
    pass


class MonitoringException(StockeyException):
    """Exception raised for monitoring-related errors."""
    pass


class BacktestException(StockeyException):
    """Exception raised for backtesting errors."""
    pass


class FeatureException(StockeyException):
    """Exception raised for feature engineering errors."""
    pass


class HumanOverrideException(StockeyException):
    """Exception raised when human override is required."""
    pass


class EmergencyStopException(StockeyException):
    """Exception raised when emergency stop is triggered."""
    pass
