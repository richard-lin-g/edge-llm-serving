# EdgeServe D15 demo - Windows one-command startup (native llama.cpp + native Python)
# Usage (PowerShell, from repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\run_demo_win.ps1
# Options:
#   -Model C:\models\qwen2.5-3b-instruct-q4_k_m.gguf -LlamaExe C:\llama\cuda\llama-server.exe
#   -LlamaPort 18080 -AppPort 18081 -Ngl 99 -Threads 8 -Ctx 2048
# NOTE: this file is intentionally ASCII-only. Windows PowerShell 5.1 reads .ps1 as ANSI;
#       UTF-8 Chinese punctuation inside strings breaks parsing (found by D16 acceptance run).
param(
    [string]$Model = "C:\models\qwen2.5-3b-instruct-q4_k_m.gguf",
    [string]$LlamaExe = "C:\llama\cuda\llama-server.exe",
    [int]$LlamaPort = 18080,
    [int]$AppPort = 18081,
    [int]$Ngl = 99,
    [int]$Threads = 8,
    [int]$Ctx = 2048
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path $LlamaExe)) { throw "llama-server not found: $LlamaExe (install per README section 3.1)" }
if (-not (Test-Path $Model))    { throw "model not found: $Model (download per README section 3.2)" }

try { python -c "import fastapi, uvicorn, httpx" 2>$null } catch { throw "missing python deps: pip install -r requirements.txt" }
if ($LASTEXITCODE -ne 0) { throw "missing python deps: pip install -r requirements.txt" }

$health = "http://127.0.0.1:$LlamaPort/health"
$up = $false
try { $r = Invoke-RestMethod -Uri $health -TimeoutSec 3; $up = ($r.status -eq "ok") } catch {}

if (-not $up) {
    Write-Host "[1/2] starting llama-server :$LlamaPort  (ctx=$Ctx threads=$Threads ngl=$Ngl)"
    $llamaArgs = @("-m", $Model, "-c", "$Ctx", "-t", "$Threads", "-b", "512", "-ub", "64",
                   "-ngl", "$Ngl", "--host", "127.0.0.1", "--port", "$LlamaPort", "--no-webui")
    Start-Process -FilePath $LlamaExe -ArgumentList $llamaArgs -WindowStyle Hidden
    for ($i = 1; $i -le 90; $i++) {
        Start-Sleep -Seconds 1
        try {
            $r = Invoke-RestMethod -Uri $health -TimeoutSec 2
            if ($r.status -eq "ok") { Write-Host "  ready after ${i}s"; $up = $true; break }
        } catch {}
    }
    if (-not $up) { throw "llama-server not ready in 90s: check VRAM (needs ~3 GB), port, or antivirus" }
} else {
    Write-Host "[skip] llama-server already listening on $LlamaPort"
}

Write-Host "[2/2] starting FastAPI -> http://127.0.0.1:$AppPort"
$env:LLAMA_URL = "http://127.0.0.1:$LlamaPort"
python -m uvicorn app.server:app --host 127.0.0.1 --port $AppPort
