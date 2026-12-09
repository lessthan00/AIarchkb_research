# One-click launcher for the native Windows desktop UI (NiceGUI + pywebview)
$RepoRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "env.ps1")

Push-Location $RepoRoot
try {
    uv run --python 3.12 ai-arch-kb desktop @args
} finally {
    Pop-Location
}
