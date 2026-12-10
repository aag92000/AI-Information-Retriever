# Sets up AI Information Retriever on Windows.
# Run from the repository root:  .\scripts\setup_windows.ps1
$ErrorActionPreference = "Stop"

Write-Host "Creating virtual environment (.venv)..."
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"

if (-not (Test-Path "air.toml")) { Copy-Item "air.toml.example" "air.toml" }

Write-Host "Checking Ollama models..."
$models = (ollama list) 2>$null
foreach ($m in @("llama3.2:3b", "nomic-embed-text")) {
    if ($models -notmatch [regex]::Escape($m)) {
        Write-Host "Pulling $m ..."
        ollama pull $m
    }
}

Write-Host ""
Write-Host "Done. Next:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  air doctor"
Write-Host "  air ingest C:\path\to\your\documents"
Write-Host "  air chat"
