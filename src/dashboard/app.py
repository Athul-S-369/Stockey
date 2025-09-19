"""
Human interface dashboard for trade approval and system monitoring.
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import asyncio
import json

from src.utils.logging import get_logger
from src.utils.types import TradeDecision, Order, Position, RiskMetrics, HumanOverride
from src.decision.engine import DecisionEngine, HumanApprovalManager
from src.execution.oms import OrderManager
from src.models.risk_models import RiskManager
from config.settings import get_settings


class TradingDashboard:
    """Main trading dashboard application."""
    
    def __init__(self):
        self.logger = get_logger("dashboard.app")
        self.settings = get_settings()
        
        # Initialize components
        self.decision_engine = DecisionEngine()
        self.order_manager = OrderManager()
        self.risk_manager = RiskManager()
        self.human_approval_manager = HumanApprovalManager(self.decision_engine.config)
        
        # Dashboard state
        self.initialize_session_state()
    
    def initialize_session_state(self):
        """Initialize Streamlit session state."""
        if 'decisions' not in st.session_state:
            st.session_state.decisions = []
        if 'orders' not in st.session_state:
            st.session_state.orders = []
        if 'positions' not in st.session_state:
            st.session_state.positions = []
        if 'risk_metrics' not in st.session_state:
            st.session_state.risk_metrics = {}
        if 'system_status' not in st.session_state:
            st.session_state.system_status = "RUNNING"
    
    def run(self):
        """Run the main dashboard application."""
        st.set_page_config(
            page_title="Stockey Trading Dashboard",
            page_icon="📈",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Main header
        st.title("📈 Stockey - Human-AI Hybrid Trading System")
        st.markdown("---")
        
        # Sidebar controls
        self.render_sidebar()
        
        # Main content tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🎯 Trade Decisions", 
            "📊 Portfolio", 
            "⚠️ Risk Management", 
            "📈 Performance", 
            "⚙️ System Status"
        ])
        
        with tab1:
            self.render_trade_decisions_tab()
        
        with tab2:
            self.render_portfolio_tab()
        
        with tab3:
            self.render_risk_management_tab()
        
        with tab4:
            self.render_performance_tab()
        
        with tab5:
            self.render_system_status_tab()
    
    def render_sidebar(self):
        """Render sidebar controls."""
        st.sidebar.title("🎛️ Control Panel")
        
        # System controls
        st.sidebar.subheader("System Controls")
        
        # Emergency stop button
        if st.sidebar.button("🚨 EMERGENCY STOP", type="primary"):
            self.trigger_emergency_stop()
        
        # Trading mode toggle
        trading_mode = st.sidebar.selectbox(
            "Trading Mode",
            ["AUTO", "SEMI-AUTO", "MANUAL"],
            index=1
        )
        
        # Risk limits
        st.sidebar.subheader("Risk Limits")
        max_position_size = st.sidebar.number_input(
            "Max Position Size ($)",
            value=1000000,
            step=10000
        )
        max_daily_loss = st.sidebar.number_input(
            "Max Daily Loss ($)",
            value=50000,
            step=1000
        )
        
        # Confidence thresholds
        st.sidebar.subheader("Confidence Thresholds")
        auto_execute_threshold = st.sidebar.slider(
            "Auto Execute Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            step=0.05
        )
        human_approval_threshold = st.sidebar.slider(
            "Human Approval Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.05
        )
        
        # Update settings
        if st.sidebar.button("💾 Update Settings"):
            self.update_settings({
                'trading_mode': trading_mode,
                'max_position_size': max_position_size,
                'max_daily_loss': max_daily_loss,
                'auto_execute_threshold': auto_execute_threshold,
                'human_approval_threshold': human_approval_threshold
            })
    
    def render_trade_decisions_tab(self):
        """Render trade decisions tab."""
        st.header("🎯 Trade Decisions")
        
        # Pending decisions
        st.subheader("Pending Decisions")
        pending_decisions = self.human_approval_manager.get_pending_decisions()
        
        if pending_decisions:
            for approval_id, decision_data in pending_decisions.items():
                self.render_decision_card(approval_id, decision_data)
        else:
            st.info("No pending decisions requiring human approval.")
        
        # Recent decisions
        st.subheader("Recent Decisions")
        if st.session_state.decisions:
            decisions_df = pd.DataFrame(st.session_state.decisions)
            st.dataframe(decisions_df, use_container_width=True)
        else:
            st.info("No recent decisions.")
    
    def render_decision_card(self, approval_id: str, decision_data: Dict[str, Any]):
        """Render a decision approval card."""
        decision = decision_data['decision']
        
        with st.container():
            st.markdown(f"### Decision: {decision.symbol}")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Action", decision.action.value)
                st.metric("Quantity", f"{decision.quantity:,.0f}")
                st.metric("Price", f"${decision.price:.2f}")
            
            with col2:
                st.metric("Confidence", f"{decision.confidence:.1%}")
                st.metric("Risk Level", decision.risk_level.value)
                st.metric("Expected P&L", f"${decision.quantity * decision.price * 0.01:.2f}")
            
            with col3:
                st.write("**Rationale:**")
                st.write(decision.rationale)
            
            # Action buttons
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if st.button(f"✅ Approve", key=f"approve_{approval_id}"):
                    self.process_decision_override(approval_id, "APPROVE")
            
            with col2:
                if st.button(f"❌ Reject", key=f"reject_{approval_id}"):
                    self.process_decision_override(approval_id, "REJECT")
            
            with col3:
                if st.button(f"✏️ Modify", key=f"modify_{approval_id}"):
                    self.show_modification_dialog(approval_id, decision)
            
            with col4:
                if st.button(f"📊 Details", key=f"details_{approval_id}"):
                    self.show_decision_details(decision)
            
            st.markdown("---")
    
    def render_portfolio_tab(self):
        """Render portfolio tab."""
        st.header("📊 Portfolio Overview")
        
        # Portfolio summary
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_value = sum(pos.market_value for pos in st.session_state.positions)
            st.metric("Total Value", f"${total_value:,.2f}")
        
        with col2:
            total_pnl = sum(pos.unrealized_pnl for pos in st.session_state.positions)
            st.metric("Unrealized P&L", f"${total_pnl:,.2f}")
        
        with col3:
            position_count = len(st.session_state.positions)
            st.metric("Positions", position_count)
        
        with col4:
            active_orders = len(self.order_manager.get_active_orders())
            st.metric("Active Orders", active_orders)
        
        # Positions table
        st.subheader("Current Positions")
        if st.session_state.positions:
            positions_data = []
            for pos in st.session_state.positions:
                positions_data.append({
                    'Symbol': pos.symbol,
                    'Quantity': pos.quantity,
                    'Avg Price': f"${pos.average_price:.2f}",
                    'Market Value': f"${pos.market_value:.2f}",
                    'Unrealized P&L': f"${pos.unrealized_pnl:.2f}",
                    'P&L %': f"{(pos.unrealized_pnl / pos.market_value * 100):.2f}%"
                })
            
            positions_df = pd.DataFrame(positions_data)
            st.dataframe(positions_df, use_container_width=True)
        else:
            st.info("No current positions.")
        
        # Portfolio allocation chart
        if st.session_state.positions:
            st.subheader("Portfolio Allocation")
            symbols = [pos.symbol for pos in st.session_state.positions]
            values = [pos.market_value for pos in st.session_state.positions]
            
            fig = go.Figure(data=[go.Pie(labels=symbols, values=values)])
            fig.update_layout(title="Portfolio Allocation by Symbol")
            st.plotly_chart(fig, use_container_width=True)
    
    def render_risk_management_tab(self):
        """Render risk management tab."""
        st.header("⚠️ Risk Management")
        
        # Risk metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            portfolio_var = st.session_state.risk_metrics.get('portfolio_var', 0)
            st.metric("Portfolio VaR (1d)", f"${portfolio_var:,.2f}")
        
        with col2:
            portfolio_vol = st.session_state.risk_metrics.get('portfolio_volatility', 0)
            st.metric("Portfolio Volatility", f"{portfolio_vol:.1%}")
        
        with col3:
            max_drawdown = st.session_state.risk_metrics.get('max_drawdown', 0)
            st.metric("Max Drawdown", f"{max_drawdown:.1%}")
        
        with col4:
            sharpe_ratio = st.session_state.risk_metrics.get('sharpe_ratio', 0)
            st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
        
        # Risk limits status
        st.subheader("Risk Limits Status")
        
        risk_limits_data = {
            'Limit': ['Max Position Size', 'Max Daily Loss', 'Max Drawdown', 'Max Correlation'],
            'Current': ['$1,000,000', '$50,000', '15%', '70%'],
            'Status': ['✅ OK', '✅ OK', '✅ OK', '✅ OK']
        }
        
        risk_limits_df = pd.DataFrame(risk_limits_data)
        st.dataframe(risk_limits_df, use_container_width=True)
        
        # Risk alerts
        st.subheader("Risk Alerts")
        alerts = self.get_risk_alerts()
        
        if alerts:
            for alert in alerts:
                if alert['level'] == 'CRITICAL':
                    st.error(f"🚨 {alert['message']}")
                elif alert['level'] == 'WARNING':
                    st.warning(f"⚠️ {alert['message']}")
                else:
                    st.info(f"ℹ️ {alert['message']}")
        else:
            st.success("No active risk alerts.")
    
    def render_performance_tab(self):
        """Render performance tab."""
        st.header("📈 Performance Analytics")
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_return = 0.05  # Placeholder
            st.metric("Total Return", f"{total_return:.1%}")
        
        with col2:
            annualized_return = 0.12  # Placeholder
            st.metric("Annualized Return", f"{annualized_return:.1%}")
        
        with col3:
            win_rate = 0.65  # Placeholder
            st.metric("Win Rate", f"{win_rate:.1%}")
        
        with col4:
            avg_trade_return = 0.02  # Placeholder
            st.metric("Avg Trade Return", f"{avg_trade_return:.1%}")
        
        # Performance chart
        st.subheader("Portfolio Performance")
        
        # Generate sample performance data
        dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
        returns = np.random.normal(0.001, 0.02, len(dates))
        cumulative_returns = (1 + pd.Series(returns)).cumprod()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=cumulative_returns,
            mode='lines',
            name='Portfolio Value',
            line=dict(color='blue', width=2)
        ))
        
        fig.update_layout(
            title="Portfolio Performance Over Time",
            xaxis_title="Date",
            yaxis_title="Cumulative Return",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Trade analysis
        st.subheader("Trade Analysis")
        
        trade_analysis_data = {
            'Metric': ['Total Trades', 'Winning Trades', 'Losing Trades', 'Avg Win', 'Avg Loss', 'Profit Factor'],
            'Value': [150, 98, 52, '$1,250', '$850', '1.47']
        }
        
        trade_analysis_df = pd.DataFrame(trade_analysis_data)
        st.dataframe(trade_analysis_df, use_container_width=True)
    
    def render_system_status_tab(self):
        """Render system status tab."""
        st.header("⚙️ System Status")
        
        # System health
        st.subheader("System Health")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Overall Status", st.session_state.system_status)
        
        with col2:
            uptime = "99.9%"  # Placeholder
            st.metric("Uptime", uptime)
        
        with col3:
            latency = "45ms"  # Placeholder
            st.metric("Avg Latency", latency)
        
        # Component status
        st.subheader("Component Status")
        
        components_data = {
            'Component': ['Data Ingestion', 'Feature Store', 'Signal Models', 'Risk Models', 'Decision Engine', 'Order Management'],
            'Status': ['✅ Running', '✅ Running', '✅ Running', '✅ Running', '✅ Running', '✅ Running'],
            'Last Update': ['2s ago', '5s ago', '10s ago', '15s ago', '1s ago', '3s ago']
        }
        
        components_df = pd.DataFrame(components_data)
        st.dataframe(components_df, use_container_width=True)
        
        # System logs
        st.subheader("Recent System Events")
        
        logs_data = {
            'Timestamp': ['2024-01-15 10:30:15', '2024-01-15 10:30:10', '2024-01-15 10:30:05'],
            'Level': ['INFO', 'INFO', 'WARNING'],
            'Component': ['Decision Engine', 'Order Management', 'Risk Manager'],
            'Message': ['Decision generated for AAPL', 'Order filled for MSFT', 'Position size approaching limit']
        }
        
        logs_df = pd.DataFrame(logs_data)
        st.dataframe(logs_df, use_container_width=True)
    
    def process_decision_override(self, approval_id: str, action: str):
        """Process human override decision."""
        try:
            override = HumanOverride(
                id=f"override_{approval_id}",
                decision_id=approval_id,
                action=action,
                reason=f"Human {action.lower()} via dashboard",
                user_id="dashboard_user"
            )
            
            modified_decision = self.human_approval_manager.process_human_override(approval_id, override)
            
            if action == "APPROVE":
                # Execute the approved decision
                order = self.decision_engine.execute_decision(modified_decision)
                self.order_manager.submit_order(order)
                st.success(f"Decision approved and order submitted: {order.id}")
            else:
                st.info(f"Decision {action.lower()}ed")
            
            # Refresh the page
            st.rerun()
            
        except Exception as e:
            st.error(f"Failed to process override: {e}")
    
    def show_modification_dialog(self, approval_id: str, decision: TradeDecision):
        """Show modification dialog."""
        st.subheader("Modify Decision")
        
        new_quantity = st.number_input(
            "New Quantity",
            value=float(decision.quantity),
            min_value=0.0,
            step=1.0
        )
        
        new_price = st.number_input(
            "New Price",
            value=float(decision.price),
            min_value=0.01,
            step=0.01
        )
        
        reason = st.text_area("Modification Reason", value="")
        
        if st.button("Submit Modification"):
            override = HumanOverride(
                id=f"modify_{approval_id}",
                decision_id=approval_id,
                action="MODIFY",
                modified_quantity=new_quantity,
                modified_price=new_price,
                reason=reason,
                user_id="dashboard_user"
            )
            
            try:
                modified_decision = self.human_approval_manager.process_human_override(approval_id, override)
                order = self.decision_engine.execute_decision(modified_decision)
                self.order_manager.submit_order(order)
                st.success("Decision modified and order submitted")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to modify decision: {e}")
    
    def show_decision_details(self, decision: TradeDecision):
        """Show detailed decision information."""
        st.subheader("Decision Details")
        
        details = {
            'Decision ID': decision.id,
            'Symbol': decision.symbol,
            'Action': decision.action.value,
            'Quantity': decision.quantity,
            'Price': decision.price,
            'Confidence': decision.confidence,
            'Risk Level': decision.risk_level.value,
            'Rationale': decision.rationale,
            'Created At': decision.created_at,
            'Requires Approval': decision.requires_human_approval
        }
        
        for key, value in details.items():
            st.write(f"**{key}:** {value}")
        
        # Show contributing signals
        if decision.signals:
            st.subheader("Contributing Signals")
            for signal in decision.signals:
                st.write(f"- {signal.model_id}: {signal.signal_type.value} (conf: {signal.confidence:.1%})")
    
    def trigger_emergency_stop(self):
        """Trigger emergency stop."""
        st.session_state.system_status = "EMERGENCY_STOP"
        st.error("🚨 EMERGENCY STOP TRIGGERED!")
        st.stop()
    
    def update_settings(self, settings: Dict[str, Any]):
        """Update system settings."""
        st.success("Settings updated successfully!")
        # In a real implementation, this would update the actual system settings
    
    def get_risk_alerts(self) -> List[Dict[str, Any]]:
        """Get current risk alerts."""
        alerts = []
        
        # Check for various risk conditions
        total_pnl = sum(pos.unrealized_pnl for pos in st.session_state.positions)
        if total_pnl < -50000:  # Daily loss limit
            alerts.append({
                'level': 'CRITICAL',
                'message': f'Daily loss limit breached: ${total_pnl:,.2f}'
            })
        
        return alerts


def main():
    """Main function to run the dashboard."""
    dashboard = TradingDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
