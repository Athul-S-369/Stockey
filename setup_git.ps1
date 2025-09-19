Write-Host "Setting up Git repository..." -ForegroundColor Green

# Initialize git repository
git init

# Add remote origin
git remote add origin https://github.com/Athul-S-369/Stockey.git

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: Human-AI Hybrid Trading System (Stockey)"

Write-Host "Git setup complete!" -ForegroundColor Green
Write-Host "Remote origin added: https://github.com/Athul-S-369/Stockey.git" -ForegroundColor Cyan
