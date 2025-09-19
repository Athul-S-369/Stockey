"""
Risk management models for portfolio and position risk assessment.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

from src.utils.logging import get_logger, log_risk_event
from src.utils.exceptions import RiskException, ModelException
from src.utils.types import RiskMetrics, RiskLevel, Position, Order
from config.settings import get_settings


@dataclass
class RiskConfig:
    """Risk model configuration."""
    confidence_levels: List[float] = None
    lookback_periods: List[int] = None
    max_correlation: float = 0.7
    max_position_size: float = 1000000
    max_daily_loss: float = 50000
    max_drawdown: float = 0.15
    
    def __post_init__(self):
        if self.confidence_levels is None:
            self.confidence_levels = [0.95, 0.99]
        if self.lookback_periods is None:
            self.lookback_periods = [5, 10, 20, 50, 100]


class VaRModel:
    """Value at Risk calculation model."""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.logger = get_logger("models.var")
    
    def calculate_var(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk using historical simulation."""
        try:
            if len(returns) < 30:
                raise RiskException("Insufficient data for VaR calculation")
            
            # Remove NaN values
            returns = returns.dropna()
            
            # Historical VaR
            var_percentile = (1 - confidence_level) * 100
            var_value = np.percentile(returns, var_percentile)
            
            return float(var_value)
            
        except Exception as e:
            self.logger.error(f"VaR calculation failed: {e}")
            raise RiskException(f"VaR calculation error: {e}")
    
    def calculate_parametric_var(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """Calculate VaR using parametric method (normal distribution)."""
        try:
            if len(returns) < 30:
                raise RiskException("Insufficient data for parametric VaR")
            
            returns = returns.dropna()
            mean_return = returns.mean()
            std_return = returns.std()
            
            # Z-score for confidence level
            z_score = stats.norm.ppf(1 - confidence_level)
            
            # Parametric VaR
            var_value = mean_return + z_score * std_return
            
            return float(var_value)
            
        except Exception as e:
            self.logger.error(f"Parametric VaR calculation failed: {e}")
            raise RiskException(f"Parametric VaR calculation error: {e}")
    
    def calculate_expected_shortfall(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """Calculate Expected Shortfall (Conditional VaR)."""
        try:
            var_value = self.calculate_var(returns, confidence_level)
            
            # Expected Shortfall is the mean of returns below VaR
            tail_returns = returns[returns <= var_value]
            
            if len(tail_returns) == 0:
                return var_value
            
            es_value = tail_returns.mean()
            
            return float(es_value)
            
        except Exception as e:
            self.logger.error(f"Expected Shortfall calculation failed: {e}")
            raise RiskException(f"Expected Shortfall calculation error: {e}")


class VolatilityModel:
    """Volatility estimation and forecasting model."""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.logger = get_logger("models.volatility")
    
    def calculate_realized_volatility(self, returns: pd.Series, window: int = 20) -> pd.Series:
        """Calculate realized volatility using rolling window."""
        try:
            # Annualized volatility
            volatility = returns.rolling(window=window).std() * np.sqrt(252)
            return volatility
            
        except Exception as e:
            self.logger.error(f"Realized volatility calculation failed: {e}")
            raise RiskException(f"Volatility calculation error: {e}")
    
    def calculate_garch_volatility(self, returns: pd.Series) -> pd.Series:
        """Calculate GARCH volatility (simplified implementation)."""
        try:
            # Simplified GARCH(1,1) model
            # In practice, you'd use a proper GARCH library like arch
            
            returns_squared = returns ** 2
            volatility = pd.Series(index=returns.index, dtype=float)
            
            # Initialize with unconditional variance
            unconditional_var = returns_squared.mean()
            volatility.iloc[0] = np.sqrt(unconditional_var)
            
            # GARCH parameters (these would be estimated in practice)
            omega = 0.000001  # Constant term
            alpha = 0.1       # ARCH term
            beta = 0.85       # GARCH term
            
            # Calculate GARCH volatility
            for i in range(1, len(returns)):
                volatility.iloc[i] = np.sqrt(
                    omega + alpha * returns_squared.iloc[i-1] + beta * volatility.iloc[i-1]**2
                )
            
            return volatility * np.sqrt(252)  # Annualize
            
        except Exception as e:
            self.logger.error(f"GARCH volatility calculation failed: {e}")
            raise RiskException(f"GARCH volatility calculation error: {e}")
    
    def calculate_atr_volatility(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Calculate volatility using Average True Range."""
        try:
            # True Range calculation
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = true_range.rolling(window=window).mean()
            
            # Convert to volatility estimate
            volatility = atr / close * np.sqrt(252)
            
            return volatility
            
        except Exception as e:
            self.logger.error(f"ATR volatility calculation failed: {e}")
            raise RiskException(f"ATR volatility calculation error: {e}")


class CorrelationModel:
    """Correlation and covariance modeling."""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.logger = get_logger("models.correlation")
    
    def calculate_rolling_correlation(self, returns1: pd.Series, returns2: pd.Series, window: int = 20) -> pd.Series:
        """Calculate rolling correlation between two return series."""
        try:
            correlation = returns1.rolling(window=window).corr(returns2)
            return correlation
            
        except Exception as e:
            self.logger.error(f"Rolling correlation calculation failed: {e}")
            raise RiskException(f"Correlation calculation error: {e}")
    
    def calculate_correlation_matrix(self, returns_df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Calculate rolling correlation matrix."""
        try:
            correlation_matrix = returns_df.rolling(window=window).corr()
            return correlation_matrix
            
        except Exception as e:
            self.logger.error(f"Correlation matrix calculation failed: {e}")
            raise RiskException(f"Correlation matrix calculation error: {e}")
    
    def detect_correlation_regime_change(self, correlation: pd.Series, threshold: float = 0.3) -> List[datetime]:
        """Detect significant changes in correlation."""
        try:
            # Calculate correlation changes
            correlation_changes = correlation.diff().abs()
            
            # Find regime changes
            regime_changes = correlation_changes[correlation_changes > threshold].index.tolist()
            
            return regime_changes
            
        except Exception as e:
            self.logger.error(f"Correlation regime detection failed: {e}")
            raise RiskException(f"Correlation regime detection error: {e}")


class DrawdownModel:
    """Drawdown analysis and risk metrics."""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.logger = get_logger("models.drawdown")
    
    def calculate_drawdown(self, cumulative_returns: pd.Series) -> pd.Series:
        """Calculate drawdown series."""
        try:
            # Calculate running maximum
            running_max = cumulative_returns.expanding().max()
            
            # Calculate drawdown
            drawdown = (cumulative_returns - running_max) / running_max
            
            return drawdown
            
        except Exception as e:
            self.logger.error(f"Drawdown calculation failed: {e}")
            raise RiskException(f"Drawdown calculation error: {e}")
    
    def calculate_max_drawdown(self, cumulative_returns: pd.Series) -> float:
        """Calculate maximum drawdown."""
        try:
            drawdown = self.calculate_drawdown(cumulative_returns)
            max_drawdown = drawdown.min()
            
            return float(max_drawdown)
            
        except Exception as e:
            self.logger.error(f"Maximum drawdown calculation failed: {e}")
            raise RiskException(f"Maximum drawdown calculation error: {e}")
    
    def calculate_drawdown_duration(self, cumulative_returns: pd.Series) -> pd.Series:
        """Calculate drawdown duration."""
        try:
            drawdown = self.calculate_drawdown(cumulative_returns)
            
            # Find drawdown periods
            in_drawdown = drawdown < 0
            drawdown_duration = in_drawdown.groupby((~in_drawdown).cumsum()).cumsum()
            
            return drawdown_duration
            
        except Exception as e:
            self.logger.error(f"Drawdown duration calculation failed: {e}")
            raise RiskException(f"Drawdown duration calculation error: {e}")


class PortfolioRiskModel:
    """Portfolio-level risk assessment."""
    
    def __init__(self, config: RiskConfig):
        self.config = config
        self.logger = get_logger("models.portfolio_risk")
        self.var_model = VaRModel(config)
        self.volatility_model = VolatilityModel(config)
        self.correlation_model = CorrelationModel(config)
        self.drawdown_model = DrawdownModel(config)
    
    def calculate_portfolio_var(self, positions: List[Position], returns_df: pd.DataFrame, confidence_level: float = 0.95) -> float:
        """Calculate portfolio Value at Risk."""
        try:
            if not positions:
                return 0.0
            
            # Calculate portfolio weights
            total_value = sum(pos.market_value for pos in positions)
            weights = np.array([pos.market_value / total_value for pos in positions])
            
            # Get symbols
            symbols = [pos.symbol for pos in positions]
            
            # Calculate portfolio returns
            portfolio_returns = (returns_df[symbols] * weights).sum(axis=1)
            
            # Calculate VaR
            var_value = self.var_model.calculate_var(portfolio_returns, confidence_level)
            
            return var_value
            
        except Exception as e:
            self.logger.error(f"Portfolio VaR calculation failed: {e}")
            raise RiskException(f"Portfolio VaR calculation error: {e}")
    
    def calculate_portfolio_volatility(self, positions: List[Position], returns_df: pd.DataFrame, window: int = 20) -> float:
        """Calculate portfolio volatility."""
        try:
            if not positions:
                return 0.0
            
            # Calculate portfolio weights
            total_value = sum(pos.market_value for pos in positions)
            weights = np.array([pos.market_value / total_value for pos in positions])
            
            # Get symbols
            symbols = [pos.symbol for pos in positions]
            
            # Calculate portfolio returns
            portfolio_returns = (returns_df[symbols] * weights).sum(axis=1)
            
            # Calculate volatility
            volatility = portfolio_returns.std() * np.sqrt(252)
            
            return float(volatility)
            
        except Exception as e:
            self.logger.error(f"Portfolio volatility calculation failed: {e}")
            raise RiskException(f"Portfolio volatility calculation error: {e}")
    
    def calculate_concentration_risk(self, positions: List[Position]) -> Dict[str, float]:
        """Calculate concentration risk metrics."""
        try:
            if not positions:
                return {}
            
            total_value = sum(pos.market_value for pos in positions)
            
            # Calculate position weights
            weights = [pos.market_value / total_value for pos in positions]
            
            # Herfindahl-Hirschman Index (concentration measure)
            hhi = sum(w**2 for w in weights)
            
            # Maximum position weight
            max_weight = max(weights)
            
            # Number of positions representing 80% of portfolio
            sorted_weights = sorted(weights, reverse=True)
            cumulative_weight = 0
            positions_80_percent = 0
            for weight in sorted_weights:
                cumulative_weight += weight
                positions_80_percent += 1
                if cumulative_weight >= 0.8:
                    break
            
            return {
                'hhi': hhi,
                'max_position_weight': max_weight,
                'positions_80_percent': positions_80_percent,
                'total_positions': len(positions)
            }
            
        except Exception as e:
            self.logger.error(f"Concentration risk calculation failed: {e}")
            raise RiskException(f"Concentration risk calculation error: {e}")
    
    def assess_risk_limits(self, positions: List[Position], returns_df: pd.DataFrame) -> Dict[str, Any]:
        """Assess portfolio against risk limits."""
        try:
            risk_assessment = {
                'timestamp': datetime.now(),
                'positions_count': len(positions),
                'total_value': sum(pos.market_value for pos in positions),
                'risk_limits_breached': [],
                'risk_metrics': {}
            }
            
            if not positions:
                return risk_assessment
            
            # Calculate risk metrics
            portfolio_var = self.calculate_portfolio_var(positions, returns_df)
            portfolio_volatility = self.calculate_portfolio_volatility(positions, returns_df)
            concentration_risk = self.calculate_concentration_risk(positions)
            
            risk_assessment['risk_metrics'] = {
                'portfolio_var': portfolio_var,
                'portfolio_volatility': portfolio_volatility,
                'concentration_risk': concentration_risk
            }
            
            # Check risk limits
            if portfolio_var > self.config.max_daily_loss:
                risk_assessment['risk_limits_breached'].append('daily_loss_limit')
            
            if portfolio_volatility > 0.3:  # 30% annual volatility limit
                risk_assessment['risk_limits_breached'].append('volatility_limit')
            
            if concentration_risk['max_position_weight'] > 0.2:  # 20% max position
                risk_assessment['risk_limits_breached'].append('concentration_limit')
            
            # Log risk assessment
            if risk_assessment['risk_limits_breached']:
                log_risk_event("RISK_LIMITS_BREACHED", risk_assessment)
            
            return risk_assessment
            
        except Exception as e:
            self.logger.error(f"Risk limits assessment failed: {e}")
            raise RiskException(f"Risk limits assessment error: {e}")


class RiskManager:
    """Main risk management orchestrator."""
    
    def __init__(self):
        self.config = RiskConfig()
        self.logger = get_logger("models.risk_manager")
        self.settings = get_settings()
        
        # Initialize risk models
        self.var_model = VaRModel(self.config)
        self.volatility_model = VolatilityModel(self.config)
        self.correlation_model = CorrelationModel(self.config)
        self.drawdown_model = DrawdownModel(self.config)
        self.portfolio_risk_model = PortfolioRiskModel(self.config)
    
    def calculate_comprehensive_risk_metrics(self, symbol: str, returns: pd.Series, 
                                            high: pd.Series = None, low: pd.Series = None, 
                                            close: pd.Series = None) -> RiskMetrics:
        """Calculate comprehensive risk metrics for a symbol."""
        try:
            # Calculate VaR metrics
            var_1d = self.var_model.calculate_var(returns, 0.95)
            var_5d = self.var_model.calculate_var(returns, 0.99)
            expected_shortfall = self.var_model.calculate_expected_shortfall(returns, 0.95)
            
            # Calculate volatility
            volatility = self.volatility_model.calculate_realized_volatility(returns)
            current_volatility = volatility.iloc[-1] if not volatility.empty else 0.0
            
            # Calculate beta (simplified - would need market returns)
            beta = 1.0  # Placeholder
            
            # Calculate Sharpe ratio (simplified)
            sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0.0
            
            # Calculate maximum drawdown
            cumulative_returns = (1 + returns).cumprod()
            max_drawdown = self.drawdown_model.calculate_max_drawdown(cumulative_returns)
            
            # Create risk metrics
            risk_metrics = RiskMetrics(
                symbol=symbol,
                var_1d=var_1d,
                var_5d=var_5d,
                expected_shortfall=expected_shortfall,
                volatility=current_volatility,
                beta=beta,
                sharpe_ratio=sharpe_ratio,
                max_drawdown=max_drawdown
            )
            
            return risk_metrics
            
        except Exception as e:
            self.logger.error(f"Risk metrics calculation failed for {symbol}: {e}")
            raise RiskException(f"Risk metrics calculation error: {e}")
    
    def check_position_risk(self, position: Position, current_price: float) -> Dict[str, Any]:
        """Check individual position risk."""
        try:
            # Calculate position metrics
            position_value = position.quantity * current_price
            unrealized_pnl = (current_price - position.average_price) * position.quantity
            
            # Check position size limit
            size_limit_breach = position_value > self.config.max_position_size
            
            # Check daily loss limit
            daily_loss_breach = abs(unrealized_pnl) > self.config.max_daily_loss
            
            risk_assessment = {
                'symbol': position.symbol,
                'position_value': position_value,
                'unrealized_pnl': unrealized_pnl,
                'size_limit_breach': size_limit_breach,
                'daily_loss_breach': daily_loss_breach,
                'risk_level': self._determine_risk_level(size_limit_breach, daily_loss_breach)
            }
            
            if size_limit_breach or daily_loss_breach:
                log_risk_event("POSITION_RISK_BREACH", risk_assessment)
            
            return risk_assessment
            
        except Exception as e:
            self.logger.error(f"Position risk check failed for {position.symbol}: {e}")
            raise RiskException(f"Position risk check error: {e}")
    
    def _determine_risk_level(self, size_breach: bool, loss_breach: bool) -> RiskLevel:
        """Determine risk level based on breaches."""
        if size_breach and loss_breach:
            return RiskLevel.CRITICAL
        elif size_breach or loss_breach:
            return RiskLevel.HIGH
        else:
            return RiskLevel.LOW
    
    def calculate_position_size_limit(self, symbol: str, volatility: float, 
                                   confidence_level: float = 0.95) -> float:
        """Calculate maximum position size based on risk limits."""
        try:
            # Calculate VaR-based position size
            var_limit = self.config.max_daily_loss
            
            # Position size = VaR limit / (price * volatility * z_score)
            z_score = stats.norm.ppf(1 - confidence_level)
            max_position_size = var_limit / (volatility * abs(z_score))
            
            # Apply overall position size limit
            max_position_size = min(max_position_size, self.config.max_position_size)
            
            return max_position_size
            
        except Exception as e:
            self.logger.error(f"Position size limit calculation failed: {e}")
            return self.config.max_position_size
    
    def generate_risk_report(self, positions: List[Position], returns_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive risk report."""
        try:
            report = {
                'timestamp': datetime.now(),
                'portfolio_summary': {
                    'total_positions': len(positions),
                    'total_value': sum(pos.market_value for pos in positions),
                    'total_unrealized_pnl': sum(pos.unrealized_pnl for pos in positions)
                },
                'risk_metrics': {},
                'risk_assessment': {},
                'recommendations': []
            }
            
            if positions:
                # Portfolio risk assessment
                risk_assessment = self.portfolio_risk_model.assess_risk_limits(positions, returns_df)
                report['risk_assessment'] = risk_assessment
                
                # Generate recommendations
                if risk_assessment['risk_limits_breached']:
                    report['recommendations'].append("Consider reducing position sizes")
                    report['recommendations'].append("Review portfolio concentration")
                
                # Individual position analysis
                position_risks = []
                for position in positions:
                    # This would need current prices in practice
                    position_risk = self.check_position_risk(position, position.average_price)
                    position_risks.append(position_risk)
                
                report['position_risks'] = position_risks
            
            return report
            
        except Exception as e:
            self.logger.error(f"Risk report generation failed: {e}")
            raise RiskException(f"Risk report generation error: {e}")
