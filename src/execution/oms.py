"""
Order Management System (OMS) for trade execution and order lifecycle management.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import pandas as pd
import numpy as np

from src.utils.logging import get_logger, log_trade_event
from src.utils.exceptions import ExecutionException, OrderException, BrokerException
from src.utils.types import Order, OrderStatus, OrderType, OrderSide, Position, MarketData
from config.settings import get_settings


class ExecutionAlgorithm(str, Enum):
    """Execution algorithm types."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    TWAP = "TWAP"
    VWAP = "VWAP"
    ICEBERG = "ICEBERG"
    ADAPTIVE = "ADAPTIVE"


@dataclass
class ExecutionConfig:
    """Execution configuration parameters."""
    default_algorithm: ExecutionAlgorithm = ExecutionAlgorithm.LIMIT
    max_slippage: float = 0.001  # 0.1%
    order_timeout: int = 30  # seconds
    twap_duration: int = 300  # 5 minutes
    vwap_duration: int = 600  # 10 minutes
    iceberg_display_size: float = 1000  # shares
    adaptive_aggressiveness: float = 0.5  # 0-1 scale
    retry_attempts: int = 3
    retry_delay: int = 5  # seconds


@dataclass
class ExecutionResult:
    """Execution result data."""
    order_id: str
    symbol: str
    executed_quantity: float
    average_price: float
    total_cost: float
    commission: float
    slippage: float
    execution_time: datetime
    algorithm_used: ExecutionAlgorithm
    fills: List[Dict[str, Any]]


class OrderBook:
    """Simple order book for tracking orders."""
    
    def __init__(self):
        self.orders: Dict[str, Order] = {}
        self.logger = get_logger("execution.orderbook")
    
    def add_order(self, order: Order) -> None:
        """Add order to the book."""
        self.orders[order.id] = order
        log_trade_event("ORDER_ADDED", {
            'order_id': order.id,
            'symbol': order.symbol,
            'side': order.side.value,
            'quantity': float(order.quantity),
            'price': float(order.price) if order.price else None
        })
    
    def update_order(self, order_id: str, updates: Dict[str, Any]) -> None:
        """Update order with new information."""
        if order_id in self.orders:
            order = self.orders[order_id]
            for key, value in updates.items():
                if hasattr(order, key):
                    setattr(order, key, value)
            order.updated_at = datetime.now()
            
            log_trade_event("ORDER_UPDATED", {
                'order_id': order_id,
                'updates': updates
            })
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID."""
        return self.orders.get(order_id)
    
    def get_orders_by_symbol(self, symbol: str) -> List[Order]:
        """Get all orders for a symbol."""
        return [order for order in self.orders.values() if order.symbol == symbol]
    
    def get_active_orders(self) -> List[Order]:
        """Get all active orders."""
        active_statuses = [OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED]
        return [order for order in self.orders.values() if order.status in active_statuses]
    
    def remove_order(self, order_id: str) -> None:
        """Remove order from the book."""
        if order_id in self.orders:
            del self.orders[order_id]
            log_trade_event("ORDER_REMOVED", {'order_id': order_id})


class MarketImpactModel:
    """Model for estimating market impact of orders."""
    
    def __init__(self):
        self.logger = get_logger("execution.market_impact")
    
    def estimate_impact(self, symbol: str, quantity: float, side: OrderSide, 
                       current_price: float, volume_profile: Dict[str, float] = None) -> Dict[str, float]:
        """Estimate market impact of an order."""
        try:
            # Simplified market impact model
            # In practice, this would use sophisticated models like Almgren-Chriss
            
            # Base impact factors
            base_impact = 0.0001  # 0.01% base impact
            
            # Size impact (square root model)
            size_impact = base_impact * np.sqrt(abs(quantity) / 1000)
            
            # Side impact (buy orders typically have higher impact)
            side_multiplier = 1.2 if side == OrderSide.BUY else 1.0
            
            # Volume impact (higher volume = lower impact)
            volume_multiplier = 1.0
            if volume_profile and 'avg_volume' in volume_profile:
                volume_ratio = abs(quantity) / volume_profile['avg_volume']
                volume_multiplier = 1.0 + volume_ratio * 0.5
            
            # Calculate total impact
            total_impact = size_impact * side_multiplier * volume_multiplier
            
            # Temporary vs permanent impact (simplified)
            temporary_impact = total_impact * 0.6
            permanent_impact = total_impact * 0.4
            
            return {
                'total_impact': total_impact,
                'temporary_impact': temporary_impact,
                'permanent_impact': permanent_impact,
                'impact_price': current_price * (1 + total_impact) if side == OrderSide.BUY else current_price * (1 - total_impact)
            }
            
        except Exception as e:
            self.logger.error(f"Market impact estimation failed: {e}")
            return {
                'total_impact': 0.001,
                'temporary_impact': 0.0006,
                'permanent_impact': 0.0004,
                'impact_price': current_price
            }


class ExecutionAlgorithm:
    """Base class for execution algorithms."""
    
    def __init__(self, config: ExecutionConfig):
        self.config = config
        self.logger = get_logger("execution.algorithm")
    
    async def execute(self, order: Order, market_data: MarketData) -> ExecutionResult:
        """Execute order using the algorithm."""
        raise NotImplementedError("Subclasses must implement execute method")


class LimitOrderAlgorithm(ExecutionAlgorithm):
    """Limit order execution algorithm."""
    
    async def execute(self, order: Order, market_data: MarketData) -> ExecutionResult:
        """Execute limit order."""
        try:
            # Check if limit price can be filled
            if order.side == OrderSide.BUY:
                if market_data.ask <= order.price:
                    # Can fill at ask price
                    fill_price = market_data.ask
                    fill_quantity = min(order.quantity, market_data.ask_size or order.quantity)
                else:
                    # Cannot fill immediately
                    return ExecutionResult(
                        order_id=order.id,
                        symbol=order.symbol,
                        executed_quantity=0.0,
                        average_price=0.0,
                        total_cost=0.0,
                        commission=0.0,
                        slippage=0.0,
                        execution_time=datetime.now(),
                        algorithm_used=ExecutionAlgorithm.LIMIT,
                        fills=[]
                    )
            else:  # SELL
                if market_data.bid >= order.price:
                    # Can fill at bid price
                    fill_price = market_data.bid
                    fill_quantity = min(order.quantity, market_data.bid_size or order.quantity)
                else:
                    # Cannot fill immediately
                    return ExecutionResult(
                        order_id=order.id,
                        symbol=order.symbol,
                        executed_quantity=0.0,
                        average_price=0.0,
                        total_cost=0.0,
                        commission=0.0,
                        slippage=0.0,
                        execution_time=datetime.now(),
                        algorithm_used=ExecutionAlgorithm.LIMIT,
                        fills=[]
                    )
            
            # Calculate execution metrics
            total_cost = fill_quantity * fill_price
            commission = total_cost * 0.001  # 0.1% commission
            slippage = abs(fill_price - market_data.close) / market_data.close
            
            return ExecutionResult(
                order_id=order.id,
                symbol=order.symbol,
                executed_quantity=fill_quantity,
                average_price=fill_price,
                total_cost=total_cost,
                commission=commission,
                slippage=slippage,
                execution_time=datetime.now(),
                algorithm_used=ExecutionAlgorithm.LIMIT,
                fills=[{
                    'quantity': fill_quantity,
                    'price': fill_price,
                    'timestamp': datetime.now()
                }]
            )
            
        except Exception as e:
            self.logger.error(f"Limit order execution failed: {e}")
            raise ExecutionException(f"Limit order execution error: {e}")


class TWAPAlgorithm(ExecutionAlgorithm):
    """Time-Weighted Average Price execution algorithm."""
    
    async def execute(self, order: Order, market_data: MarketData) -> ExecutionResult:
        """Execute TWAP order."""
        try:
            # Split order into smaller chunks over time
            duration_seconds = self.config.twap_duration
            chunk_size = order.quantity / (duration_seconds // 10)  # Execute every 10 seconds
            
            fills = []
            total_executed = 0.0
            total_cost = 0.0
            
            start_time = datetime.now()
            end_time = start_time + timedelta(seconds=duration_seconds)
            
            while datetime.now() < end_time and total_executed < order.quantity:
                # Execute chunk
                chunk_quantity = min(chunk_size, order.quantity - total_executed)
                
                # Use market price for execution
                fill_price = market_data.ask if order.side == OrderSide.BUY else market_data.bid
                
                fill = {
                    'quantity': chunk_quantity,
                    'price': fill_price,
                    'timestamp': datetime.now()
                }
                fills.append(fill)
                
                total_executed += chunk_quantity
                total_cost += chunk_quantity * fill_price
                
                # Wait before next execution
                await asyncio.sleep(10)
            
            # Calculate final metrics
            average_price = total_cost / total_executed if total_executed > 0 else 0.0
            commission = total_cost * 0.001
            slippage = abs(average_price - market_data.close) / market_data.close
            
            return ExecutionResult(
                order_id=order.id,
                symbol=order.symbol,
                executed_quantity=total_executed,
                average_price=average_price,
                total_cost=total_cost,
                commission=commission,
                slippage=slippage,
                execution_time=datetime.now(),
                algorithm_used=ExecutionAlgorithm.TWAP,
                fills=fills
            )
            
        except Exception as e:
            self.logger.error(f"TWAP execution failed: {e}")
            raise ExecutionException(f"TWAP execution error: {e}")


class VWAPAlgorithm(ExecutionAlgorithm):
    """Volume-Weighted Average Price execution algorithm."""
    
    async def execute(self, order: Order, market_data: MarketData) -> ExecutionResult:
        """Execute VWAP order."""
        try:
            # Simplified VWAP implementation
            # In practice, this would use historical volume data
            
            # Execute order proportionally to market volume
            target_vwap = market_data.close  # Simplified
            
            # Execute as limit orders around VWAP
            if order.side == OrderSide.BUY:
                limit_price = target_vwap * 1.001  # Slightly above VWAP
            else:
                limit_price = target_vwap * 0.999  # Slightly below VWAP
            
            # Create limit order and execute
            limit_order = Order(
                id=order.id,
                symbol=order.symbol,
                side=order.side,
                order_type=OrderType.LIMIT,
                quantity=order.quantity,
                price=limit_price
            )
            
            # Execute the limit order
            limit_algorithm = LimitOrderAlgorithm(self.config)
            result = await limit_algorithm.execute(limit_order, market_data)
            result.algorithm_used = ExecutionAlgorithm.VWAP
            
            return result
            
        except Exception as e:
            self.logger.error(f"VWAP execution failed: {e}")
            raise ExecutionException(f"VWAP execution error: {e}")


class OrderManager:
    """Main order management system."""
    
    def __init__(self, config: Optional[ExecutionConfig] = None):
        self.config = config or ExecutionConfig()
        self.logger = get_logger("execution.order_manager")
        self.settings = get_settings()
        
        # Initialize components
        self.order_book = OrderBook()
        self.market_impact_model = MarketImpactModel()
        
        # Execution algorithms
        self.algorithms = {
            ExecutionAlgorithm.LIMIT: LimitOrderAlgorithm(self.config),
            ExecutionAlgorithm.TWAP: TWAPAlgorithm(self.config),
            ExecutionAlgorithm.VWAP: VWAPAlgorithm(self.config)
        }
        
        # Active executions
        self.active_executions: Dict[str, asyncio.Task] = {}
    
    def submit_order(self, order: Order) -> str:
        """Submit order for execution."""
        try:
            # Validate order
            self._validate_order(order)
            
            # Add to order book
            self.order_book.add_order(order)
            
            # Start execution task
            execution_task = asyncio.create_task(self._execute_order(order))
            self.active_executions[order.id] = execution_task
            
            log_trade_event("ORDER_SUBMITTED", {
                'order_id': order.id,
                'symbol': order.symbol,
                'side': order.side.value,
                'quantity': float(order.quantity),
                'order_type': order.order_type.value
            })
            
            return order.id
            
        except Exception as e:
            self.logger.error(f"Order submission failed: {e}")
            raise OrderException(f"Order submission error: {e}")
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order."""
        try:
            order = self.order_book.get_order(order_id)
            if not order:
                return False
            
            # Cancel execution task
            if order_id in self.active_executions:
                self.active_executions[order_id].cancel()
                del self.active_executions[order_id]
            
            # Update order status
            self.order_book.update_order(order_id, {'status': OrderStatus.CANCELLED})
            
            log_trade_event("ORDER_CANCELLED", {'order_id': order_id})
            return True
            
        except Exception as e:
            self.logger.error(f"Order cancellation failed: {e}")
            return False
    
    def modify_order(self, order_id: str, modifications: Dict[str, Any]) -> bool:
        """Modify an active order."""
        try:
            order = self.order_book.get_order(order_id)
            if not order:
                return False
            
            # Validate modifications
            self._validate_modifications(order, modifications)
            
            # Update order
            self.order_book.update_order(order_id, modifications)
            
            log_trade_event("ORDER_MODIFIED", {
                'order_id': order_id,
                'modifications': modifications
            })
            
            return True
            
        except Exception as e:
            self.logger.error(f"Order modification failed: {e}")
            return False
    
    async def _execute_order(self, order: Order) -> None:
        """Execute order using appropriate algorithm."""
        try:
            # Get market data (simplified - would come from data feed)
            market_data = await self._get_market_data(order.symbol)
            
            # Select execution algorithm
            algorithm = self._select_algorithm(order)
            
            # Execute order
            result = await algorithm.execute(order, market_data)
            
            # Update order with execution results
            self._update_order_with_execution(order, result)
            
            # Clean up execution task
            if order.id in self.active_executions:
                del self.active_executions[order.id]
            
        except Exception as e:
            self.logger.error(f"Order execution failed for {order.id}: {e}")
            self.order_book.update_order(order.id, {'status': OrderStatus.REJECTED})
    
    def _validate_order(self, order: Order) -> None:
        """Validate order before submission."""
        if order.quantity <= 0:
            raise OrderException("Order quantity must be positive")
        
        if order.price and order.price <= 0:
            raise OrderException("Order price must be positive")
        
        if order.order_type == OrderType.LIMIT and not order.price:
            raise OrderException("Limit orders must have a price")
    
    def _validate_modifications(self, order: Order, modifications: Dict[str, Any]) -> None:
        """Validate order modifications."""
        if 'quantity' in modifications and modifications['quantity'] <= 0:
            raise OrderException("Modified quantity must be positive")
        
        if 'price' in modifications and modifications['price'] <= 0:
            raise OrderException("Modified price must be positive")
    
    def _select_algorithm(self, order: Order) -> ExecutionAlgorithm:
        """Select execution algorithm based on order type."""
        algorithm_map = {
            OrderType.LIMIT: ExecutionAlgorithm.LIMIT,
            OrderType.MARKET: ExecutionAlgorithm.LIMIT,  # Use limit for market orders
            OrderType.TWAP: ExecutionAlgorithm.TWAP,
            OrderType.VWAP: ExecutionAlgorithm.VWAP
        }
        
        algorithm_type = algorithm_map.get(order.order_type, ExecutionAlgorithm.LIMIT)
        return self.algorithms[algorithm_type]
    
    async def _get_market_data(self, symbol: str) -> MarketData:
        """Get current market data for symbol."""
        # Simplified market data - in practice, this would come from data feed
        return MarketData(
            symbol=symbol,
            timestamp=datetime.now(),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            volume=1000000,
            bid=100.4,
            ask=100.6,
            bid_size=1000,
            ask_size=1000
        )
    
    def _update_order_with_execution(self, order: Order, result: ExecutionResult) -> None:
        """Update order with execution results."""
        updates = {
            'status': OrderStatus.FILLED if result.executed_quantity >= order.quantity else OrderStatus.PARTIALLY_FILLED,
            'filled_quantity': result.executed_quantity,
            'average_price': result.average_price,
            'commission': result.commission,
            'updated_at': datetime.now()
        }
        
        self.order_book.update_order(order.id, updates)
        
        log_trade_event("ORDER_EXECUTED", {
            'order_id': order.id,
            'executed_quantity': result.executed_quantity,
            'average_price': result.average_price,
            'total_cost': result.total_cost,
            'slippage': result.slippage
        })
    
    def get_order_status(self, order_id: str) -> Optional[Dict[str, Any]]:
        """Get order status and details."""
        order = self.order_book.get_order(order_id)
        if not order:
            return None
        
        return {
            'order_id': order.id,
            'symbol': order.symbol,
            'side': order.side.value,
            'order_type': order.order_type.value,
            'quantity': float(order.quantity),
            'price': float(order.price) if order.price else None,
            'status': order.status.value,
            'filled_quantity': float(order.filled_quantity),
            'average_price': float(order.average_price) if order.average_price else None,
            'commission': float(order.commission),
            'created_at': order.created_at,
            'updated_at': order.updated_at
        }
    
    def get_active_orders(self) -> List[Dict[str, Any]]:
        """Get all active orders."""
        active_orders = self.order_book.get_active_orders()
        return [self.get_order_status(order.id) for order in active_orders]
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get execution system summary."""
        active_orders = self.order_book.get_active_orders()
        
        return {
            'timestamp': datetime.now(),
            'active_orders_count': len(active_orders),
            'active_executions_count': len(self.active_executions),
            'total_orders': len(self.order_book.orders),
            'config': {
                'default_algorithm': self.config.default_algorithm.value,
                'max_slippage': self.config.max_slippage,
                'order_timeout': self.config.order_timeout
            }
        }
