"""
Centralized logging configuration for the trading system.
"""
import logging
import sys
from pathlib import Path
from typing import Optional
from loguru import logger
from config.settings import get_settings


class TradingLogger:
    """Centralized logger for the trading system."""
    
    def __init__(self, name: str = "stockey"):
        self.name = name
        self.settings = get_settings()
        self._setup_logger()
    
    def _setup_logger(self):
        """Configure the logger with appropriate handlers."""
        # Remove default handler
        logger.remove()
        
        # Console handler with colors
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            level=self.settings.log_level,
            colorize=True
        )
        
        # File handler for all logs
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        logger.add(
            log_dir / "stockey.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="DEBUG",
            rotation="1 day",
            retention="30 days",
            compression="zip"
        )
        
        # Separate file for trading events
        logger.add(
            log_dir / "trading.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
            level="INFO",
            filter=lambda record: "TRADE" in record["extra"],
            rotation="1 day",
            retention="90 days"
        )
        
        # Separate file for errors
        logger.add(
            log_dir / "errors.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="ERROR",
            rotation="1 week",
            retention="1 year"
        )
    
    def get_logger(self, module_name: str) -> logger:
        """Get a logger instance for a specific module."""
        return logger.bind(name=f"{self.name}.{module_name}")
    
    def log_trade_event(self, event_type: str, data: dict):
        """Log trading-specific events."""
        logger.bind(TRADE=True).info(f"TRADE_EVENT: {event_type} | {data}")
    
    def log_risk_event(self, event_type: str, data: dict):
        """Log risk management events."""
        logger.bind(RISK=True).warning(f"RISK_EVENT: {event_type} | {data}")
    
    def log_model_event(self, event_type: str, data: dict):
        """Log model-related events."""
        logger.bind(MODEL=True).info(f"MODEL_EVENT: {event_type} | {data}")


# Global logger instance
trading_logger = TradingLogger()


def get_logger(module_name: str) -> logger:
    """Get a logger for a specific module."""
    return trading_logger.get_logger(module_name)


def log_trade_event(event_type: str, data: dict):
    """Log a trading event."""
    trading_logger.log_trade_event(event_type, data)


def log_risk_event(event_type: str, data: dict):
    """Log a risk event."""
    trading_logger.log_risk_event(event_type, data)


def log_model_event(event_type: str, data: dict):
    """Log a model event."""
    trading_logger.log_model_event(event_type, data)


# Convenience functions for common logging patterns
def log_order_submission(order_data: dict):
    """Log order submission."""
    log_trade_event("ORDER_SUBMITTED", order_data)


def log_order_fill(fill_data: dict):
    """Log order fill."""
    log_trade_event("ORDER_FILLED", fill_data)


def log_position_change(position_data: dict):
    """Log position change."""
    log_trade_event("POSITION_CHANGED", position_data)


def log_risk_limit_breach(limit_data: dict):
    """Log risk limit breach."""
    log_risk_event("LIMIT_BREACH", limit_data)


def log_model_prediction(prediction_data: dict):
    """Log model prediction."""
    log_model_event("PREDICTION", prediction_data)
