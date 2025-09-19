"""
Decision engine that combines signals with risk management to produce trading decisions.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import asyncio

from src.utils.logging import get_logger, log_trade_event
from src.utils.exceptions import RiskException, HumanOverrideException, ValidationException
from src.utils.types import (
    Signal, SignalType, RiskLevel, TradeDecision, Order, OrderSide, 
    OrderType, Position, RiskMetrics, HumanOverride
)
from src.models.signal_models import SignalGenerator
from src.models.risk_models import RiskManager
from config.settings import get_settings


class DecisionStatus(str, Enum):
    """Decision status enumeration."""
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    MODIFIED = "MODIFIED"
    EXECUTED = "EXECUTED"
    CANCELLED = "CANCELLED"


@dataclass
class DecisionConfig:
    """Decision engine configuration."""
    # Signal aggregation
    min_confidence_threshold: float = 0.6
    min_signal_strength: float = 0.3
    signal_consensus_threshold: float = 0.7
    
    # Risk limits
    max_position_size: float = 1000000
    max_daily_loss: float = 50000
    max_portfolio_exposure: float = 0.8
    max_correlation_threshold: float = 0.7
    
    # Human approval triggers
    human_approval_threshold: float = 0.4
    large_trade_threshold: float = 100000
    low_confidence_threshold: float = 0.3
    
    # Execution parameters
    default_order_type: OrderType = OrderType.LIMIT
    slippage_tolerance: float = 0.001
    order_timeout: int = 30


class SignalAggregator:
    """Aggregates multiple signals into a single decision signal."""
    
    def __init__(self, config: DecisionConfig):
        self.config = config
        self.logger = get_logger("decision.signal_aggregator")
    
    def aggregate_signals(self, signals: List[Signal]) -> Dict[str, Any]:
        """Aggregate multiple signals into a single decision."""
        try:
            if not signals:
                return {
                    'aggregated_signal': SignalType.NEUTRAL,
                    'confidence': 0.0,
                    'strength': 0.0,
                    'consensus': 0.0,
                    'rationale': 'No signals available'
                }
            
            # Separate signals by type
            long_signals = [s for s in signals if s.signal_type == SignalType.LONG]
            short_signals = [s for s in signals if s.signal_type == SignalType.SHORT]
            neutral_signals = [s for s in signals if s.signal_type == SignalType.NEUTRAL]
            
            # Calculate weighted averages
            long_confidence = np.mean([s.confidence for s in long_signals]) if long_signals else 0.0
            short_confidence = np.mean([s.confidence for s in short_signals]) if short_signals else 0.0
            
            long_strength = np.mean([s.strength for s in long_signals]) if long_signals else 0.0
            short_strength = np.mean([s.strength for s in short_signals]) if short_signals else 0.0
            
            # Determine dominant signal
            if long_confidence > short_confidence and long_confidence > self.config.min_confidence_threshold:
                aggregated_signal = SignalType.LONG
                confidence = long_confidence
                strength = long_strength
            elif short_confidence > long_confidence and short_confidence > self.config.min_confidence_threshold:
                aggregated_signal = SignalType.SHORT
                confidence = short_confidence
                strength = short_strength
            else:
                aggregated_signal = SignalType.NEUTRAL
                confidence = max(long_confidence, short_confidence)
                strength = max(long_strength, short_strength)
            
            # Calculate consensus
            total_signals = len(signals)
            consensus_signals = len([s for s in signals if s.signal_type == aggregated_signal])
            consensus = consensus_signals / total_signals if total_signals > 0 else 0.0
            
            # Generate rationale
            rationale = self._generate_rationale(signals, aggregated_signal, confidence, consensus)
            
            return {
                'aggregated_signal': aggregated_signal,
                'confidence': confidence,
                'strength': strength,
                'consensus': consensus,
                'rationale': rationale,
                'signal_count': total_signals,
                'contributing_signals': signals
            }
            
        except Exception as e:
            self.logger.error(f"Signal aggregation failed: {e}")
            return {
                'aggregated_signal': SignalType.NEUTRAL,
                'confidence': 0.0,
                'strength': 0.0,
                'consensus': 0.0,
                'rationale': f'Aggregation error: {e}'
            }
    
    def _generate_rationale(self, signals: List[Signal], aggregated_signal: SignalType, 
                          confidence: float, consensus: float) -> str:
        """Generate human-readable rationale for the decision."""
        try:
            rationale_parts = []
            
            # Signal summary
            rationale_parts.append(f"Aggregated {len(signals)} signals")
            rationale_parts.append(f"Consensus: {consensus:.1%}")
            rationale_parts.append(f"Confidence: {confidence:.1%}")
            
            # Top contributing signals
            sorted_signals = sorted(signals, key=lambda s: s.confidence, reverse=True)
            top_signals = sorted_signals[:3]
            
            for signal in top_signals:
                rationale_parts.append(
                    f"{signal.model_id}: {signal.signal_type.value} "
                    f"(conf: {signal.confidence:.1%}, strength: {signal.strength:.1%})"
                )
            
            return " | ".join(rationale_parts)
            
        except Exception as e:
            return f"Rationale generation failed: {e}"


class PositionSizer:
    """Calculates optimal position sizes based on signals and risk constraints."""
    
    def __init__(self, config: DecisionConfig):
        self.config = config
        self.logger = get_logger("decision.position_sizer")
    
    def calculate_position_size(self, signal: Dict[str, Any], current_price: float, 
                             available_capital: float, volatility: float = 0.02,
                             current_positions: List[Position] = None) -> Dict[str, Any]:
        """Calculate optimal position size."""
        try:
            if current_positions is None:
                current_positions = []
            
            # Base position size calculation
            signal_strength = signal['strength']
            confidence = signal['confidence']
            
            # Kelly criterion-inspired sizing
            kelly_fraction = self._calculate_kelly_fraction(confidence, volatility)
            
            # Apply signal strength multiplier
            position_fraction = kelly_fraction * signal_strength
            
            # Calculate dollar amount
            position_value = available_capital * position_fraction
            
            # Apply risk limits
            position_value = min(position_value, self.config.max_position_size)
            
            # Check portfolio exposure limits
            total_exposure = sum(pos.market_value for pos in current_positions)
            max_additional_exposure = available_capital * self.config.max_portfolio_exposure - total_exposure
            position_value = min(position_value, max_additional_exposure)
            
            # Calculate quantity
            quantity = position_value / current_price
            
            return {
                'position_value': position_value,
                'quantity': quantity,
                'position_fraction': position_fraction,
                'kelly_fraction': kelly_fraction,
                'risk_adjusted': True
            }
            
        except Exception as e:
            self.logger.error(f"Position sizing failed: {e}")
            return {
                'position_value': 0.0,
                'quantity': 0.0,
                'position_fraction': 0.0,
                'kelly_fraction': 0.0,
                'risk_adjusted': False,
                'error': str(e)
            }
    
    def _calculate_kelly_fraction(self, confidence: float, volatility: float) -> float:
        """Calculate Kelly criterion fraction."""
        try:
            # Simplified Kelly criterion
            # f = (bp - q) / b
            # where b = odds, p = probability of win, q = probability of loss
            
            # Convert confidence to win probability
            win_probability = confidence
            
            # Assume 1:1 odds (b = 1)
            odds = 1.0
            
            # Kelly fraction
            kelly_fraction = (odds * win_probability - (1 - win_probability)) / odds
            
            # Apply volatility adjustment
            volatility_adjustment = min(1.0, 0.02 / volatility)  # Reduce size for high volatility
            
            # Cap at reasonable maximum
            kelly_fraction = min(kelly_fraction * volatility_adjustment, 0.25)  # Max 25% of capital
            
            return max(0.0, kelly_fraction)  # Ensure non-negative
            
        except Exception as e:
            self.logger.warning(f"Kelly fraction calculation failed: {e}")
            return 0.1  # Default conservative fraction


class RiskChecker:
    """Validates decisions against risk limits."""
    
    def __init__(self, config: DecisionConfig):
        self.config = config
        self.logger = get_logger("decision.risk_checker")
        self.risk_manager = RiskManager()
    
    def validate_decision(self, decision: TradeDecision, current_positions: List[Position],
                        portfolio_value: float) -> Dict[str, Any]:
        """Validate trading decision against risk limits."""
        try:
            validation_result = {
                'is_valid': True,
                'risk_level': RiskLevel.LOW,
                'violations': [],
                'warnings': [],
                'recommendations': []
            }
            
            # Check position size limits
            if decision.quantity * decision.price > self.config.max_position_size:
                validation_result['violations'].append('position_size_limit')
                validation_result['is_valid'] = False
            
            # Check portfolio exposure
            current_exposure = sum(pos.market_value for pos in current_positions)
            new_exposure = current_exposure + (decision.quantity * decision.price)
            exposure_ratio = new_exposure / portfolio_value
            
            if exposure_ratio > self.config.max_portfolio_exposure:
                validation_result['violations'].append('portfolio_exposure_limit')
                validation_result['is_valid'] = False
            
            # Check daily loss limits
            # This would require current P&L calculation
            # For now, we'll use a simplified check
            if decision.confidence < self.config.min_confidence_threshold:
                validation_result['warnings'].append('low_confidence')
            
            # Determine risk level
            if validation_result['violations']:
                validation_result['risk_level'] = RiskLevel.CRITICAL
            elif validation_result['warnings']:
                validation_result['risk_level'] = RiskLevel.MEDIUM
            else:
                validation_result['risk_level'] = RiskLevel.LOW
            
            # Generate recommendations
            if validation_result['violations']:
                validation_result['recommendations'].append('Reduce position size')
                validation_result['recommendations'].append('Review portfolio allocation')
            
            if validation_result['warnings']:
                validation_result['recommendations'].append('Consider additional risk controls')
            
            return validation_result
            
        except Exception as e:
            self.logger.error(f"Decision validation failed: {e}")
            return {
                'is_valid': False,
                'risk_level': RiskLevel.CRITICAL,
                'violations': ['validation_error'],
                'warnings': [],
                'recommendations': ['Review decision parameters'],
                'error': str(e)
            }


class HumanApprovalManager:
    """Manages human approval workflows."""
    
    def __init__(self, config: DecisionConfig):
        self.config = config
        self.logger = get_logger("decision.human_approval")
        self.pending_decisions = {}
    
    def requires_human_approval(self, decision: TradeDecision) -> bool:
        """Determine if decision requires human approval."""
        try:
            # Check confidence threshold
            if decision.confidence < self.config.human_approval_threshold:
                return True
            
            # Check trade size
            trade_value = decision.quantity * decision.price
            if trade_value > self.config.large_trade_threshold:
                return True
            
            # Check risk level
            if decision.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Human approval check failed: {e}")
            return True  # Default to requiring approval on error
    
    def submit_for_approval(self, decision: TradeDecision) -> str:
        """Submit decision for human approval."""
        try:
            approval_id = f"approval_{decision.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            self.pending_decisions[approval_id] = {
                'decision': decision,
                'submitted_at': datetime.now(),
                'status': DecisionStatus.PENDING
            }
            
            self.logger.info(f"Decision {decision.id} submitted for human approval: {approval_id}")
            return approval_id
            
        except Exception as e:
            self.logger.error(f"Failed to submit decision for approval: {e}")
            raise HumanOverrideException(f"Approval submission failed: {e}")
    
    def process_human_override(self, approval_id: str, override: HumanOverride) -> TradeDecision:
        """Process human override decision."""
        try:
            if approval_id not in self.pending_decisions:
                raise HumanOverrideException(f"Approval ID {approval_id} not found")
            
            pending_decision = self.pending_decisions[approval_id]
            original_decision = pending_decision['decision']
            
            # Apply modifications
            if override.action == "APPROVE":
                modified_decision = original_decision
                modified_decision.requires_human_approval = False
            elif override.action == "MODIFY":
                modified_decision = original_decision.copy()
                if override.modified_quantity:
                    modified_decision.quantity = override.modified_quantity
                if override.modified_price:
                    modified_decision.price = override.modified_price
                modified_decision.requires_human_approval = False
            elif override.action == "REJECT":
                modified_decision = original_decision
                modified_decision.status = DecisionStatus.REJECTED
            else:
                raise HumanOverrideException(f"Unknown override action: {override.action}")
            
            # Update status
            pending_decision['status'] = DecisionStatus.APPROVED if override.action != "REJECT" else DecisionStatus.REJECTED
            pending_decision['override'] = override
            
            self.logger.info(f"Human override processed for {approval_id}: {override.action}")
            return modified_decision
            
        except Exception as e:
            self.logger.error(f"Human override processing failed: {e}")
            raise HumanOverrideException(f"Override processing failed: {e}")
    
    def get_pending_decisions(self) -> Dict[str, Any]:
        """Get all pending decisions awaiting human approval."""
        return {
            approval_id: {
                'decision': pending['decision'],
                'submitted_at': pending['submitted_at'],
                'status': pending['status']
            }
            for approval_id, pending in self.pending_decisions.items()
            if pending['status'] == DecisionStatus.PENDING
        }


class DecisionEngine:
    """Main decision engine orchestrator."""
    
    def __init__(self, config: Optional[DecisionConfig] = None):
        self.config = config or DecisionConfig()
        self.logger = get_logger("decision.engine")
        self.settings = get_settings()
        
        # Initialize components
        self.signal_aggregator = SignalAggregator(self.config)
        self.position_sizer = PositionSizer(self.config)
        self.risk_checker = RiskChecker(self.config)
        self.human_approval_manager = HumanApprovalManager(self.config)
        
        # Signal generator (would be injected in practice)
        self.signal_generator = SignalGenerator()
    
    def generate_decision(self, symbol: str, signals: List[Signal], 
                         current_price: float, available_capital: float,
                         current_positions: List[Position] = None) -> TradeDecision:
        """Generate a trading decision from signals."""
        try:
            if current_positions is None:
                current_positions = []
            
            # Aggregate signals
            aggregated_signal = self.signal_aggregator.aggregate_signals(signals)
            
            # Skip if no clear signal
            if aggregated_signal['aggregated_signal'] == SignalType.NEUTRAL:
                return self._create_neutral_decision(symbol, aggregated_signal)
            
            # Calculate position size
            sizing_result = self.position_sizer.calculate_position_size(
                aggregated_signal, current_price, available_capital,
                current_positions=current_positions
            )
            
            # Create decision
            decision = TradeDecision(
                id=f"decision_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                symbol=symbol,
                action=OrderSide.BUY if aggregated_signal['aggregated_signal'] == SignalType.LONG else OrderSide.SELL,
                quantity=sizing_result['quantity'],
                price=current_price,
                confidence=aggregated_signal['confidence'],
                risk_level=RiskLevel.LOW,  # Will be updated by risk checker
                rationale=aggregated_signal['rationale'],
                signals=signals,
                requires_human_approval=self.human_approval_manager.requires_human_approval(
                    TradeDecision(
                        id="temp",
                        symbol=symbol,
                        action=OrderSide.BUY,
                        quantity=sizing_result['quantity'],
                        price=current_price,
                        confidence=aggregated_signal['confidence'],
                        risk_level=RiskLevel.LOW,
                        rationale=""
                    )
                )
            )
            
            # Validate decision
            validation_result = self.risk_checker.validate_decision(
                decision, current_positions, available_capital
            )
            
            # Update decision with validation results
            decision.risk_level = validation_result['risk_level']
            decision.requires_human_approval = (
                decision.requires_human_approval or 
                not validation_result['is_valid'] or
                validation_result['risk_level'] in [RiskLevel.HIGH, RiskLevel.CRITICAL]
            )
            
            # Log decision
            log_trade_event("DECISION_GENERATED", {
                'symbol': symbol,
                'action': decision.action.value,
                'quantity': float(decision.quantity),
                'price': float(decision.price),
                'confidence': decision.confidence,
                'risk_level': decision.risk_level.value,
                'requires_approval': decision.requires_human_approval
            })
            
            return decision
            
        except Exception as e:
            self.logger.error(f"Decision generation failed for {symbol}: {e}")
            raise ValidationException(f"Decision generation error: {e}")
    
    def _create_neutral_decision(self, symbol: str, aggregated_signal: Dict[str, Any]) -> TradeDecision:
        """Create a neutral decision when no clear signal exists."""
        return TradeDecision(
            id=f"neutral_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            symbol=symbol,
            action=OrderSide.BUY,  # Default action
            quantity=0.0,
            price=0.0,
            confidence=aggregated_signal['confidence'],
            risk_level=RiskLevel.LOW,
            rationale=f"No clear signal: {aggregated_signal['rationale']}",
            signals=aggregated_signal.get('contributing_signals', []),
            requires_human_approval=False
        )
    
    def process_decision(self, decision: TradeDecision) -> Dict[str, Any]:
        """Process a trading decision."""
        try:
            result = {
                'decision_id': decision.id,
                'status': DecisionStatus.PENDING,
                'requires_human_approval': decision.requires_human_approval,
                'next_steps': []
            }
            
            if decision.requires_human_approval:
                # Submit for human approval
                approval_id = self.human_approval_manager.submit_for_approval(decision)
                result['approval_id'] = approval_id
                result['next_steps'].append('Awaiting human approval')
            else:
                # Auto-approve and proceed to execution
                result['status'] = DecisionStatus.APPROVED
                result['next_steps'].append('Ready for execution')
            
            return result
            
        except Exception as e:
            self.logger.error(f"Decision processing failed: {e}")
            return {
                'decision_id': decision.id,
                'status': DecisionStatus.CANCELLED,
                'error': str(e),
                'next_steps': ['Review decision parameters']
            }
    
    def execute_decision(self, decision: TradeDecision) -> Order:
        """Convert decision to executable order."""
        try:
            order = Order(
                id=f"order_{decision.id}",
                symbol=decision.symbol,
                side=decision.action,
                order_type=self.config.default_order_type,
                quantity=decision.quantity,
                price=decision.price,
                metadata={
                    'decision_id': decision.id,
                    'confidence': decision.confidence,
                    'risk_level': decision.risk_level.value,
                    'rationale': decision.rationale
                }
            )
            
            log_trade_event("ORDER_CREATED", {
                'order_id': order.id,
                'symbol': order.symbol,
                'side': order.side.value,
                'quantity': float(order.quantity),
                'price': float(order.price) if order.price else None
            })
            
            return order
            
        except Exception as e:
            self.logger.error(f"Order creation failed: {e}")
            raise ValidationException(f"Order creation error: {e}")
    
    def get_decision_summary(self) -> Dict[str, Any]:
        """Get summary of recent decisions."""
        try:
            pending_decisions = self.human_approval_manager.get_pending_decisions()
            
            return {
                'timestamp': datetime.now(),
                'pending_decisions_count': len(pending_decisions),
                'pending_decisions': pending_decisions,
                'config': {
                    'min_confidence_threshold': self.config.min_confidence_threshold,
                    'human_approval_threshold': self.config.human_approval_threshold,
                    'max_position_size': self.config.max_position_size
                }
            }
            
        except Exception as e:
            self.logger.error(f"Decision summary generation failed: {e}")
            return {'error': str(e)}
