# Configure system-level external venv and CPU guardrails for ai-arch-kb
$env:PYTHONUTF8 = "1"
if (-not $env:UV_PROJECT_ENVIRONMENT) {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $env:USERPROFILE ".local\share\ai-arch-kb\venv"
}
if (-not $env:AI_ARCH_KB_ROOT) {
    $env:AI_ARCH_KB_ROOT = Join-Path $env:USERPROFILE ".local\share\ai-arch-kb\runtime"
}
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "4" }
if (-not $env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS = "4" }
if (-not $env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS = "4" }
if (-not $env:NUMEXPR_NUM_THREADS) { $env:NUMEXPR_NUM_THREADS = "4" }

New-Item -ItemType Directory -Force -Path (Split-Path $env:UV_PROJECT_ENVIRONMENT) | Out-Null
New-Item -ItemType Directory -Force -Path $env:AI_ARCH_KB_ROOT | Out-Null
