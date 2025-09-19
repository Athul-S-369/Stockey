"""
Type definitions and data models for the trading system.
"""
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel, Field, validator
from dataclasses import dataclass


class OrderSide(str, Enum):
    """Order side enumeration."""
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Order type enumeration."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"
    TWAP = "TWAP"
    VWAP = "VWAP"


class OrderStatus(str, Enum):
    """Order status enumeration."""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class TimeFrame(str, Enum):
    """Time frame enumeration."""
    TICK = "TICK"
    SECOND = "1S"
    MINUTE = "1M"
    FIVE_MINUTE = "5M"
    FIFTEEN_MINUTE = "15M"
    THIRTY_MINUTE = "30M"
    HOUR = "1H"
    FOUR_HOUR = "4H"
    DAILY = "1D"
    WEEKLY = "1W"
    MONTHLY = "1M"


class SignalType(str, Enum):
    """Signal type enumeration."""
    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"


class RiskLevel(str, Enum):
    """Risk level enumeration."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ModelType(str, Enum):
    """Model type enumeration."""
    SIGNAL = "SIGNAL"
    RISK = "RISK"
    EXECUTION = "EXECUTION"


@dataclass
class MarketData:
    """Market data structure."""
    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    bid_size: Optional[int] = None
    ask_size: Optional[int] = None


@dataclass
class TickData:
    """Tick-level market data."""
    symbol: str
    timestamp: datetime
    price: Decimal
    size: int
    side: OrderSide
    exchange: Optional[str] = None


class Order(BaseModel):
    """Order data model."""
    id: str = Field(..., description="Unique order identifier")
    symbol: str = Field(..., description="Trading symbol")
    side: OrderSide = Field(..., description="Order side")
    order_type: OrderType = Field(..., description="Order type")
    quantity: Decimal = Field(..., gt=0, description="Order quantity")
    price: Optional[Decimal] = Field(None, description="Order price (for limit orders)")
    stop_price: Optional[Decimal] = Field(None, description="Stop price")
    time_in_force: str = Field(default="DAY", description="Time in force")
    status: OrderStatus = Field(default=OrderStatus.PENDING, description="Order status")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    filled_quantity: Decimal = Field(default=Decimal("0"), description="Filled quantity")
    average_price: Optional[Decimal] = Field(None, description="Average fill price")
    commission: Decimal = Field(default=Decimal("0"), description="Commission paid")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('created_at', 'updated_at', pre=True)
    def ensure_timezone(cls, v):
        if isinstance(v, datetime) and v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v


class Position(BaseModel):
    """Position data model."""
    symbol: str = Field(..., description="Trading symbol")
    quantity: Decimal = Field(..., description="Position quantity")
    average_price: Decimal = Field(..., description="Average entry price")
    market_value: Decimal = Field(..., description="Current market value")
    unrealized_pnl: Decimal = Field(..., description="Unrealized P&L")
    realized_pnl: Decimal = Field(default=Decimal("0"), description="Realized P&L")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class Signal(BaseModel):
    """Trading signal data model."""
    id: str = Field(..., description="Unique signal identifier")
    symbol: str = Field(..., description="Trading symbol")
    signal_type: SignalType = Field(..., description="Signal type")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Signal confidence")
    strength: float = Field(..., description="Signal strength")
    target_price: Optional[Decimal] = Field(None, description="Target price")
    stop_loss: Optional[Decimal] = Field(None, description="Stop loss price")
    time_horizon: int = Field(..., description="Time horizon in minutes")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model_id: str = Field(..., description="Model that generated the signal")
    features: Dict[str, Any] = Field(default_factory=dict, description="Feature values")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class RiskMetrics(BaseModel):
    """Risk metrics data model."""
    symbol: str = Field(..., description="Trading symbol")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    var_1d: Decimal = Field(..., description="1-day Value at Risk")
    var_5d: Decimal = Field(..., description="5-day Value at Risk")
    expected_shortfall: Decimal = Field(..., description="Expected Shortfall")
    volatility: Decimal = Field(..., description="Volatility")
    beta: Decimal = Field(..., description="Beta")
    sharpe_ratio: Decimal = Field(..., description="Sharpe ratio")
    max_drawdown: Decimal = Field(..., description="Maximum drawdown")
    correlation_matrix: Dict[str, float] = Field(default_factory=dict, description="Correlation matrix")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ModelPrediction(BaseModel):
    """Model prediction data model."""
    model_id: str = Field(..., description="Model identifier")
    symbol: str = Field(..., description="Trading symbol")
    prediction: Union[float, int, str] = Field(..., description="Model prediction")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    uncertainty: Optional[float] = Field(None, description="Prediction uncertainty")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    features: Dict[str, Any] = Field(default_factory=dict, description="Input features")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class TradeDecision(BaseModel):
    """Trade decision data model."""
    id: str = Field(..., description="Unique decision identifier")
    symbol: str = Field(..., description="Trading symbol")
    action: OrderSide = Field(..., description="Recommended action")
    quantity: Decimal = Field(..., gt=0, description="Recommended quantity")
    price: Optional[Decimal] = Field(None, description="Recommended price")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Decision confidence")
    risk_level: RiskLevel = Field(..., description="Risk level")
    rationale: str = Field(..., description="Decision rationale")
    signals: List[Signal] = Field(default_factory=list, description="Contributing signals")
    risk_metrics: Optional[RiskMetrics] = Field(None, description="Risk assessment")
    requires_human_approval: bool = Field(default=False, description="Requires human approval")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class HumanOverride(BaseModel):
    """Human override data model."""
    id: str = Field(..., description="Unique override identifier")
    decision_id: str = Field(..., description="Original decision identifier")
    action: str = Field(..., description="Override action (APPROVE/MODIFY/REJECT)")
    modified_quantity: Optional[Decimal] = Field(None, description="Modified quantity")
    modified_price: Optional[Decimal] = Field(None, description="Modified price")
    reason: str = Field(..., description="Override reason")
    user_id: str = Field(..., description="User who made the override")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class SystemHealth(BaseModel):
    """System health data model."""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = Field(..., description="Overall system status")
    components: Dict[str, str] = Field(default_factory=dict, description="Component statuses")
    metrics: Dict[str, float] = Field(default_factory=dict, description="System metrics")
    alerts: List[str] = Field(default_factory=list, description="Active alerts")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class BacktestResult(BaseModel):
    """Backtest result data model."""
    id: str = Field(..., description="Unique backtest identifier")
    start_date: datetime = Field(..., description="Backtest start date")
    end_date: datetime = Field(..., description="Backtest end date")
    initial_capital: Decimal = Field(..., description="Initial capital")
    final_capital: Decimal = Field(..., description="Final capital")
    total_return: Decimal = Field(..., description="Total return")
    sharpe_ratio: Decimal = Field(..., description="Sharpe ratio")
    max_drawdown: Decimal = Field(..., description="Maximum drawdown")
    win_rate: float = Field(..., description="Win rate")
    total_trades: int = Field(..., description="Total number of trades")
    avg_trade_return: Decimal = Field(..., description="Average trade return")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
