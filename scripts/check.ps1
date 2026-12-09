# Full code quality & test verification script
$RepoRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "env.ps1")

Push-Location $RepoRoot
try {
    Write-Host "[1/4] Checking no local .venv inside git repo..." -ForegroundColor Cyan
    if (Test-Path (Join-Path $RepoRoot ".venv")) {
        Write-Error "Found .venv inside dev repo! Dependencies must stay in external UV_PROJECT_ENVIRONMENT."
        exit 1
    }

    Write-Host "[2/4] Running Ruff lint & format check..." -ForegroundColor Cyan
    uv run --python 3.12 ruff check src tests
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --python 3.12 ruff format --check src tests
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[3/4] Running Mypy strict type check..." -ForegroundColor Cyan
    uv run --python 3.12 mypy --cache-dir "$env:MYPY_CACHE_DIR" src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[4/4] Running Pytest verification suite..." -ForegroundColor Cyan
    $PytestTmp = Join-Path $env:AI_ARCH_KB_PYTEST_CACHE "tmp"
    uv run --python 3.12 pytest -o "cache_dir=$env:AI_ARCH_KB_PYTEST_CACHE" --basetemp "$PytestTmp"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "ALL CHECKS PASSED!" -ForegroundColor Green
} finally {
    Pop-Location
}
