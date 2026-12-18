# Naimer Keyboard FA — راه‌اندازی موتور هوش مصنوعی محلی (llama.cpp + Qwen3)
# این اسکریپت به‌صورت کاملاً محلی و رایگان llama-server.exe و مدل فارسی‌دان Qwen3 را
# در مسیر %APPDATA%\NaimerFA نصب می‌کند تا دقت دیکودر به سطح نسخه مک برسد.

param(
    [ValidateSet("0.6b", "1.7b", "4b")]
    [string]$Model = "1.7b"
)

$ErrorActionPreference = "Stop"

$AppDir   = Join-Path $env:APPDATA "NaimerFA"
$LlamaDir = Join-Path $AppDir "llama"
$ModelDir = Join-Path $AppDir "models"
New-Item -ItemType Directory -Force -Path $LlamaDir, $ModelDir | Out-Null

Write-Host "1/3) دریافت آخرین نسخه llama-server.exe (Windows x64 CPU)..." -ForegroundColor Cyan
$rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" -Headers @{ "User-Agent" = "naimer-fa" }
$asset = $null
foreach ($r in $rel) {
    $a = $r.assets | Where-Object { $_.name -match "bin-win-cpu-x64\.zip$" } | Select-Object -First 1
    if ($a) { $asset = $a; break }
}
if (-not $asset) {
    throw "فایل llama-server ویندوز پیدا نشد."
}
$zipPath = Join-Path $env:TEMP $asset.name
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
Expand-Archive -Path $zipPath -DestinationPath $LlamaDir -Force
Remove-Item $zipPath -Force

# اگر داخل زیرپوشه اکسترکت شده بود، همه فایل‌ها را به پوشه اصلی منتقل کن
$exeFound = Get-ChildItem -Path $LlamaDir -Filter "llama-server.exe" -Recurse | Select-Object -First 1
if ($exeFound -and $exeFound.DirectoryName -ne $LlamaDir) {
    Copy-Item -Path (Join-Path $exeFound.DirectoryName "*") -Destination $LlamaDir -Force -Recurse
}

Write-Host "2/3) دانلود مدل Qwen3-$Model (پشتیبانی قوی از زبان فارسی)..." -ForegroundColor Cyan
if ($Model -eq "4b") {
    $modelName = "Qwen3-4B-Q4_K_M.gguf"
    $modelUrl  = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
} elseif ($Model -eq "1.7b") {
    $modelName = "Qwen3-1.7B-Q8_0.gguf"
    $modelUrl  = "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf"
} else {
    $modelName = "Qwen3-0.6B-Q8_0.gguf"
    $modelUrl  = "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
}
$modelPath = Join-Path $ModelDir $modelName
if (-not (Test-Path $modelPath)) {
    Invoke-WebRequest -Uri $modelUrl -OutFile $modelPath
}

Write-Host "3/3) به‌روزرسانی settings.json..." -ForegroundColor Cyan
$cfgPath = Join-Path $AppDir "settings.json"
if (Test-Path $cfgPath) {
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
} else {
    $cfg = [PSCustomObject]@{ llm = [PSCustomObject]@{} }
}
$cfg.llm.enabled     = $true
$cfg.llm.provider    = "llamacpp"
$cfg.llm.base_url    = "http://127.0.0.1:8080"
$cfg.llm.model       = $modelName
$cfg.llm.auto_start  = $true
$cfg.llm.shortlist   = 8
$cfg.llm.weight      = 0.88
$cfg.llm.timeout_ms  = 700
$cfg.llm.server_path = Join-Path $LlamaDir "llama-server.exe"
$cfg.llm.model_path  = $modelPath
$cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $cfgPath -Encoding UTF8

Write-Host ""
Write-Host "✓ نصب کامل شد! اکنون naimer-fa.exe را باز (یا ری‌استارت) کنید." -ForegroundColor Green
Write-Host "  مسیر مدل: $modelPath"
Write-Host "  (برای دقت بالاتر می‌توانید از -Model 1.7b استفاده کنید.)"
