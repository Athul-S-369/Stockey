# Git Setup Instructions for Stockey

## Manual Git Setup

Since the automated setup isn't working, please run these commands manually in your terminal:

### 1. Initialize Git Repository
```bash
git init
```

### 2. Add Remote Origin
```bash
git remote add origin https://github.com/Athul-S-369/Stockey.git
```

### 3. Configure Git (if not already done)
```bash
git config --global user.name "Athul-S-369"
git config --global user.email "your-email@example.com"
```

### 4. Add All Files
```bash
git add .
```

### 5. Create Initial Commit
```bash
git commit -m "Initial commit: Human-AI Hybrid Trading System (Stockey)"
```

### 6. Push to GitHub
```bash
git branch -M main
git push -u origin main
```

## Alternative: Use GitHub Desktop or VS Code

If command line git isn't working, you can:

1. Open the project in VS Code
2. Use the Source Control panel (Ctrl+Shift+G)
3. Initialize repository and push to GitHub

## Files Included in This Repository

- **Core System**: Complete human-AI hybrid trading system
- **Data Ingestion**: Market data feeds and processing
- **Feature Engineering**: Advanced feature creation pipeline
- **Signal Models**: XGBoost, LightGBM, Random Forest, LSTM models
- **Risk Management**: VaR, volatility, correlation models
- **Decision Engine**: Signal aggregation and position sizing
- **Order Management**: Smart execution algorithms
- **Human Dashboard**: Streamlit-based approval interface
- **Configuration**: Comprehensive settings management

## Next Steps

1. Complete the git setup using the commands above
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run src/dashboard/app.py`
4. Follow the Phase 0 MVP implementation guide in the README
