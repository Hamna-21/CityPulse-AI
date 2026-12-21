$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -c "import streamlit, numpy"
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Install dependencies with: python -m pip install -r requirements.txt'
    exit 1
}
python -m streamlit run app.py
