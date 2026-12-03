<#
.SYNOPSIS
    Start REX_VoiceAgent services (ai-service when local_qwen, backend, frontend)
    from configuration in the single root .env file.
#>
param(
    [switch]$SkipAiService,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $RepoRoot ".env"
$VenvPython = Join-Path $RepoRoot "venv\Scripts\python.exe"
$AiServiceDir = Join-Path $RepoRoot "ai-service"
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Python virtual environment not found at $VenvPython"
}

$EnvMap = @{
    AI_PROVIDER      = "local_qwen"
    AI_MODEL         = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    AI_SERVICE_HOST  = "127.0.0.1"
    AI_SERVICE_PORT  = "8000"
    BACKEND_HOST     = "127.0.0.1"
    BACKEND_PORT     = "8001"
    FRONTEND_PORT    = "5173"
}

if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { return }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        $EnvMap[$key] = $val
    }
}

$Provider = $EnvMap["AI_PROVIDER"].ToLowerInvariant()
$AiHost = $EnvMap["AI_SERVICE_HOST"]
$AiPort = $EnvMap["AI_SERVICE_PORT"]
$BackendHost = $EnvMap["BACKEND_HOST"]
$BackendPort = $EnvMap["BACKEND_PORT"]
$FrontendPort = $EnvMap["FRONTEND_PORT"]

$ActiveModel = switch ($Provider) {
    { $_ -in @("local_qwen", "local_ai", "local", "qwen", "ai_service", "llama_cpp") } {
        if ($EnvMap["LOCAL_AI_MODEL"]) { $EnvMap["LOCAL_AI_MODEL"] } else { $EnvMap["AI_MODEL"] }
    }
    { $_ -in @("colab", "google_colab", "google-colab", "gemma") } {
        if ($EnvMap["COLAB_MODEL"]) { $EnvMap["COLAB_MODEL"] } elseif ($EnvMap["GEMMA_MODEL"]) { $EnvMap["GEMMA_MODEL"] } else { $EnvMap["AI_MODEL"] }
    }
    { $_ -in @("kaggle", "kaggle_notebook", "kaggle-notebook") } {
        if ($EnvMap["KAGGLE_MODEL"]) { $EnvMap["KAGGLE_MODEL"] } else { $EnvMap["AI_MODEL"] }
    }
    "ollama" {
        if ($EnvMap["OLLAMA_MODEL"]) { $EnvMap["OLLAMA_MODEL"] } else { $EnvMap["AI_MODEL"] }
    }
    default {
        if ($EnvMap["OPENAI_MODEL"]) { $EnvMap["OPENAI_MODEL"] } else { $EnvMap["AI_MODEL"] }
    }
}

Write-Host "=== REX_VoiceAgent 3-Service Launcher ===" -ForegroundColor Cyan
Write-Host "  AI_PROVIDER  : $Provider"
Write-Host "  Active Model : $ActiveModel"
Write-Host "  AI Service   : http://${AiHost}:${AiPort}"
Write-Host "  Backend API  : http://${BackendHost}:${BackendPort}"
Write-Host "  Frontend UI  : http://localhost:${FrontendPort}"

if ($DryRun) {
    Write-Host "[DryRun] Verified root .env and command paths without starting processes." -ForegroundColor Yellow
    exit 0
}

$StartLocalAi = (-not $SkipAiService) -and ($Provider -in @("local_qwen", "qwen", "local_ai", "local", "ai_service", "llama_cpp"))

if ($StartLocalAi) {
    $aiCmd = "Set-Location '$AiServiceDir'; & '$VenvPython' -m uvicorn main:app --host $AiHost --port $AiPort"
    Start-Process powershell -ArgumentList "-NoExit", "-Command", $aiCmd -WindowStyle Normal
} else {
    Write-Host "  Skipping local ai-service window (AI_PROVIDER=$Provider)." -ForegroundColor DarkGray
}

$backendCmd = "Set-Location '$RepoRoot'; & '$VenvPython' -m uvicorn backend.main:app --host $BackendHost --port $BackendPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd -WindowStyle Normal

$frontendCmd = "Set-Location '$FrontendDir'; npm run dev -- --port $FrontendPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd -WindowStyle Normal

Write-Host "Launched REX_VoiceAgent service windows." -ForegroundColor Green
