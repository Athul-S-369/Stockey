# Stockey - Human-AI Hybrid Trading System
**Note:** This project is currently **under development**. Features, models, and datasets are being built and refined. Expect updates and improvements over time.

A comprehensive algorithmic trading system that combines AI-driven decision making with human oversight and safety controls.

## Architecture Overview

This system implements a sophisticated trading platform with the following key components:

### Core Modules
- **Data Ingestion Layer**: Real-time market data feeds, news, and alternative data sources
- **Feature Store**: Cleaned, versioned features for model consumption
- **Modeling Layer**: Signal models, risk models, and execution optimization
- **Decision Engine**: Combines signals with risk checks to produce trading decisions
- **Execution & OMS**: Smart order routing and order management
- **Human Interface**: Dashboard for trade approval and system monitoring
- **Monitoring**: Real-time P&L, risk metrics, and system health
- **Backtest Environment**: Reproducible testing with realistic market conditions

### Safety & Governance
- Hard automated risk limits with circuit breakers
- Human approval workflows for high-risk trades
- Comprehensive audit logging and compliance
- Model versioning and deployment gating

## Getting Started

### Prerequisites
- Python 3.9+
- Docker and Docker Compose
- Redis (for caching and message queuing)
- PostgreSQL (for metadata and audit logs)

### Installation
```bash
# Clone and setup
git clone <repository>
cd stockey

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Edit .env with your configuration

# Start services
docker-compose up -d

# Run initial setup
python scripts/setup.py
```

### Development Phases
1. **Phase 0**: Research prototype with backtesting
2. **Phase 1**: Simulation with human approval
3. **Phase 2**: Live canary with monitoring
4. **Phase 3**: Full production deployment

## Project Structure
```
stockey/
├── src/
│   ├── data/           # Data ingestion and processing
│   ├── features/       # Feature engineering and store
│   ├── models/         # ML models and training
│   ├── execution/      # Order management and execution
│   ├── risk/           # Risk management and limits
│   ├── dashboard/      # Human interface and monitoring
│   └── utils/          # Shared utilities
├── config/             # Configuration files
├── tests/              # Test suites
├── scripts/            # Setup and maintenance scripts
└── docs/               # Documentation
```

## License
Proprietary - All rights reserved
