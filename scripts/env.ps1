# Configure system-level external venv, tool caches, and CPU guardrails for ai-arch-kb
$env:PYTHONUTF8 = "1"
$BaseDir = Join-Path $env:USERPROFILE ".local\share\ai-arch-kb"
if (-not $env:UV_PROJECT_ENVIRONMENT) {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $BaseDir "venv"
}
if (-not $env:AI_ARCH_KB_ROOT) {
    $env:AI_ARCH_KB_ROOT = Join-Path $BaseDir "runtime"
}
$CacheRoot = Join-Path $BaseDir "cache"
$env:MYPY_CACHE_DIR = Join-Path $CacheRoot "mypy"
$env:RUFF_CACHE_DIR = Join-Path $CacheRoot "ruff"
$env:AI_ARCH_KB_PYTEST_CACHE = Join-Path $CacheRoot "pytest"

if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "4" }
if (-not $env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS = "4" }
if (-not $env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS = "4" }
if (-not $env:NUMEXPR_NUM_THREADS) { $env:NUMEXPR_NUM_THREADS = "4" }

New-Item -ItemType Directory -Force -Path (Split-Path $env:UV_PROJECT_ENVIRONMENT) | Out-Null
New-Item -ItemType Directory -Force -Path $env:AI_ARCH_KB_ROOT | Out-Null
New-Item -ItemType Directory -Force -Path $CacheRoot | Out-Null

$VenvScripts = Join-Path $env:UV_PROJECT_ENVIRONMENT "Scripts"
if ((Test-Path $VenvScripts) -and (($env:PATH -split ";") -notcontains $VenvScripts)) {
    $env:PATH = "$VenvScripts;$env:PATH"
}
