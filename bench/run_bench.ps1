# GPUx v0.1 -- Windows benchmark harness for community testers.
# Builds gpux_miner.exe (if missing) and runs verify + bench, captures JSON.
#
# Usage:
#   .\bench\run_bench.ps1               # default 60 s, all GPUs
#   .\bench\run_bench.ps1 -Seconds 30   # custom duration
#   .\bench\run_bench.ps1 -Device 0     # specific GPU index
#
# Output: bench/results/<gpu-name>-<timestamp>.json

param(
    [int]$Seconds = 60,
    [int]$Device  = -1,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
# Native commands write progress to stderr; do not treat that as a PowerShell error.
$PSNativeCommandUseErrorActionPreference = $false

$root      = Split-Path -Parent $PSScriptRoot
$cudaDir   = Join-Path $root 'cuda'
$resultDir = Join-Path $root 'bench\results'
$exe       = Join-Path $cudaDir 'gpux_miner.exe'

if (-not (Test-Path $resultDir)) { New-Item -ItemType Directory -Path $resultDir | Out-Null }

# Build if missing
if ((-not $SkipBuild) -and (-not (Test-Path $exe))) {
    Write-Host "[run_bench] building gpux_miner.exe..."
    Push-Location $cudaDir
    try {
        & cmd /c .\build.bat
        if ($LASTEXITCODE -ne 0) { throw "build failed" }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path $exe)) {
    Write-Error "gpux_miner.exe not found at $exe; build first"
    exit 1
}

# Set device
if ($Device -ge 0) {
    $env:CUDA_VISIBLE_DEVICES = "$Device"
}

# Run verify first (correctness gate). Use cmd.exe to avoid PS native-stderr handling.
Write-Host "[run_bench] verify..."
$verifyLog = [System.IO.Path]::GetTempFileName()
& cmd /c "`"$exe`" verify > `"$verifyLog`" 2>&1"
$rc = $LASTEXITCODE
Get-Content $verifyLog | ForEach-Object { Write-Host "  $_" }
Remove-Item $verifyLog -Force
if ($rc -ne 0) {
    Write-Host "verify FAILED -- do not submit results" -ForegroundColor Red
    exit 1
}

# Run bench, capture JSON from stdout
Write-Host "[run_bench] bench ${Seconds}s..."
$tmpJson = [System.IO.Path]::GetTempFileName()
$tmpLog  = [System.IO.Path]::GetTempFileName()
try {
    & cmd /c "`"$exe`" bench $Seconds > `"$tmpJson`" 2> `"$tmpLog`""
    $logTail = Get-Content $tmpLog | Select-Object -Last 5
    $logTail | ForEach-Object { Write-Host "  $_" }

    $json    = Get-Content $tmpJson -Raw
    if ([string]::IsNullOrWhiteSpace($json)) {
        Write-Host "bench produced no JSON; see $tmpLog" -ForegroundColor Red
        exit 1
    }
    $data    = $json | ConvertFrom-Json
} finally {
    if (Test-Path $tmpJson) { Remove-Item $tmpJson -Force }
    if (Test-Path $tmpLog)  { Remove-Item $tmpLog  -Force }
}

# Augment with system info
$augment = [pscustomobject]@{
    gpux_version       = "v0.1"
    timestamp_utc      = (Get-Date).ToUniversalTime().ToString('o')
    os                 = "Windows " + [System.Environment]::OSVersion.Version.ToString()
    cpu                = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
    driver_version     = (Get-CimInstance Win32_VideoController | Where-Object Name -like "*NVIDIA*" | Select-Object -First 1).DriverVersion
    cuda_runtime       = $null
    measurement        = $data
}

# Try to read CUDA runtime version
try {
    $cudaInfo = & nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null
    if ($cudaInfo) { $augment.driver_version = ($cudaInfo | Select-Object -First 1).Trim() }
} catch {}

$gpuName = ($data.device -replace '[^A-Za-z0-9]+','-').Trim('-')
$ts      = (Get-Date).ToString('yyyyMMdd-HHmmss')
$outFile = Join-Path $resultDir "$gpuName-$ts.json"
$augment | ConvertTo-Json -Depth 6 | Out-File -FilePath $outFile -Encoding utf8

Write-Host "`n[run_bench] result -> $outFile"
Write-Host ("[run_bench] hashrate: {0:N2} H/s on {1}" -f $data.hashrate_hps, $data.device)
Write-Host "`nSubmit by attaching $outFile to:"
Write-Host "  GitHub: https://github.com/tari-project/gpux-testing/issues  (placeholder)"
Write-Host "  or: paste contents in #gpux-testing on Tari Discord"
