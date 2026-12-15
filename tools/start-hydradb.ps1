$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$stateDirectory = Join-Path $projectRoot ".hydradb"
$tokenPath = Join-Path $stateDirectory "auth-token"

New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $stateDirectory "store") -Force | Out-Null
if (-not (Test-Path -LiteralPath $tokenPath)) {
    [System.IO.File]::WriteAllText(
        $tokenPath,
        "local-development-token-32-bytes",
        [System.Text.Encoding]::ASCII
    )
}

docker compose -f (Join-Path $projectRoot "compose.yaml") up -d
if ($LASTEXITCODE -ne 0) {
    throw "HydraDB failed to start. Make sure Docker Desktop is running."
}
