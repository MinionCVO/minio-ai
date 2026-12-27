param(
  [int]$Port = 8081,
  [string]$Device = "auto",
  [switch]$NoBrowser,
  [switch]$NoTunnel,
  [int]$WaitSeconds = 180
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
try {
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Here "python\python.exe"
$ServerScript = Join-Path $Here "web_server.py"
$LocalUrl = "http://127.0.0.1:$Port/"
$HealthUrl = "http://127.0.0.1:$Port/healthz"
$BaseDir = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { $env:TEMP }
$TempDir = Join-Path $env:TEMP "minio_public"
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

if (-not (Test-Path $Python)) {
  Write-Host "[Minio AI] Не найден встроенный Python: $Python" -ForegroundColor Red
  exit 1
}
if (-not (Test-Path $ServerScript)) {
  Write-Host "[Minio AI] Не найден web_server.py в $Here" -ForegroundColor Red
  exit 1
}

function Test-Health {
  param([string]$Url, [int]$TimeoutSec = 3)
  try {
    $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec $TimeoutSec -Headers @{ "Accept" = "application/json" }
    return ($r.StatusCode -eq 200)
  } catch {
    return $false
  }
}

function Wait-Public {
  param([string]$BaseUrl, [int]$Seconds = 80)
  $deadline = (Get-Date).AddSeconds($Seconds)
  $probe = $BaseUrl.TrimEnd("/") + "/healthz"
  while ((Get-Date) -lt $deadline) {
    if (Test-Health -Url $probe -TimeoutSec 6) { return $true }
    Start-Sleep -Milliseconds 1500
  }
  return $false
}

function Read-SharedText {
  param([string]$Path)
  try {
    if (-not (Test-Path $Path)) { return "" }
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
    try {
      $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
      return $sr.ReadToEnd()
    } finally { $fs.Dispose() }
  } catch { return "" }
}

function Show-LogTail {
  param([string]$Path, [int]$Lines = 14)
  try {
    if (Test-Path $Path) {
      $tail = Get-Content -Path $Path -Encoding UTF8 -Tail $Lines -ErrorAction SilentlyContinue
      if ($tail) { Write-Host ($tail -join [Environment]::NewLine) -ForegroundColor DarkGray }
    }
  } catch {}
}

$ownedServer = $null
$tunnelProc = $null

try {
  Write-Host ""
  Write-Host "  Minio AI — публичный запуск (полная версия)" -ForegroundColor Yellow
  Write-Host "  ------------------------------------------------" -ForegroundColor DarkGray

  if (Test-Health -Url $HealthUrl -TimeoutSec 3) {
    Write-Host "  Публичный сервер уже запущен на $LocalUrl — использую его." -ForegroundColor DarkGray
  } else {
    Write-Host "  Запускаю публичный сервер на порту $Port (устройство: $Device)…"
    $srvOut = Join-Path $TempDir "public_server_out.log"
    $srvErr = Join-Path $TempDir "public_server_err.log"
    Remove-Item -Force -ErrorAction SilentlyContinue $srvOut, $srvErr
    $srvArgs = '-X utf8 "' + $ServerScript + '" --public --port ' + $Port + ' --device ' + $Device + ' --quiet'
    $ownedServer = Start-Process -FilePath $Python -ArgumentList $srvArgs -WorkingDirectory $Here `
      -RedirectStandardOutput $srvOut -RedirectStandardError $srvErr -WindowStyle Hidden -PassThru
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
      if ($ownedServer.HasExited) { break }
      if (Test-Health -Url $HealthUrl -TimeoutSec 3) { $ready = $true; break }
      Start-Sleep -Milliseconds 800
    }
    if (-not $ready) {
      Write-Host "  [Ошибка] Публичный сервер не поднялся." -ForegroundColor Red
      Show-LogTail -Path $srvErr
      Show-LogTail -Path $srvOut
      exit 1
    }
    Write-Host "  Сервер готов: $LocalUrl" -ForegroundColor DarkGray
  }

  if ($NoTunnel) {
    Write-Host ""
    Write-Host "  Публичный сервер работает локально: $LocalUrl" -ForegroundColor Cyan
    Write-Host "  Туннель отключён флагом -NoTunnel. Останови процесс python вручную." -ForegroundColor DarkGray
    if (-not $NoBrowser) { try { Start-Process $LocalUrl } catch {} }
    $ownedServer = $null
    exit 0
  }

  # cloudflared: официальный бинарник Cloudflare для быстрого туннеля без аккаунта.
  $cfDir = Join-Path $BaseDir "MinioAI\bin"
  $cf = Join-Path $cfDir "cloudflared.exe"
  if (-not (Test-Path $cf)) {
    Write-Host "  Скачиваю cloudflared (один раз, ~56 МБ)…"
    New-Item -ItemType Directory -Force -Path $cfDir | Out-Null
    $tmpCf = $cf + ".download"
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $tmpCf -UseBasicParsing
    Move-Item -Force $tmpCf $cf
  }

  $cfOut = Join-Path $TempDir "cloudflared_out.log"
  $cfErr = Join-Path $TempDir "cloudflared_err.log"
  Remove-Item -Force -ErrorAction SilentlyContinue $cfOut, $cfErr
  Write-Host "  Создаю защищённый туннель Cloudflare…"
  $cfArgs = "tunnel --no-autoupdate --url http://127.0.0.1:$Port"
  $tunnelProc = Start-Process -FilePath $cf -ArgumentList $cfArgs -WorkingDirectory $TempDir `
    -RedirectStandardOutput $cfOut -RedirectStandardError $cfErr -WindowStyle Hidden -PassThru

  $publicUrl = $null
  $deadline = (Get-Date).AddSeconds(90)
  while ((Get-Date) -lt $deadline) {
    if ($tunnelProc.HasExited) { break }
    Start-Sleep -Milliseconds 500
    # cloudflared пишет баннер с адресом в stderr; читаем файл в режиме shared,
    # потому что процесс ещё держит его открытым.
    $text = (Read-SharedText -Path $cfErr) + "`n" + (Read-SharedText -Path $cfOut)
    $m = [regex]::Match($text, 'https://[a-z0-9-]+\.trycloudflare\.com')
    if ($m.Success) { $publicUrl = $m.Value; break }
  }
  if (-not $publicUrl) {
    Write-Host "  [Ошибка] Не удалось получить публичную ссылку Cloudflare." -ForegroundColor Red
    Show-LogTail -Path $cfErr
    Show-LogTail -Path $cfOut
    exit 1
  }

  Write-Host "  Туннель создан: $publicUrl" -ForegroundColor DarkGray
  Write-Host "  Жду, пока публичный адрес заработает (обычно 5–20 секунд)…"
  $live = Wait-Public -BaseUrl $publicUrl -Seconds 90

  $stateDir = Join-Path $BaseDir "MinioAI"
  New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
  $state = @{
    url = $publicUrl
    local_url = $LocalUrl
    port = $Port
    started = (Get-Date).ToString("s")
    server_pid = $(if ($ownedServer) { $ownedServer.Id } else { 0 })
    tunnel_pid = $tunnelProc.Id
    reachable = $live
  }
  try { $state | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $stateDir "public_url.json") } catch {}

  Write-Host ""
  if ($live) {
    Write-Host "  ГОТОВО! Публичная ссылка Minio AI:" -ForegroundColor Green
  } else {
    Write-Host "  Ссылка получена, но публичная проверка пока не прошла (DNS может подняться чуть позже):" -ForegroundColor Yellow
  }
  Write-Host ""
  Write-Host "    $publicUrl" -ForegroundColor Cyan
  Write-Host ""
  Write-Host "  Это полная версия с сервером: жёлтое солнце, нативное внимание 200K (Qwen3.5 + llama.cpp), генератор безопасных картинок Anima Turbo." -ForegroundColor Gray
  Write-Host "  У каждого посетителя свои чаты и память; твои личные данные не доступны." -ForegroundColor Gray
  Write-Host "  Ссылка работает, пока открыто это окно и компьютер включён." -ForegroundColor Gray
  Write-Host "  Ctrl+C — остановить туннель и публичный сервер." -ForegroundColor DarkGray
  Write-Host ""

  if (-not $NoBrowser) {
    try { Start-Process $publicUrl } catch {}
  }

  while ($true) {
    if ($tunnelProc.HasExited) {
      Write-Host "  Туннель завершился (код $($tunnelProc.ExitCode)). Перезапусти MinioPublic.bat." -ForegroundColor Red
      break
    }
    if ($ownedServer -and $ownedServer.HasExited) {
      Write-Host "  Публичный сервер завершился (код $($ownedServer.ExitCode))." -ForegroundColor Red
      break
    }
    Start-Sleep -Seconds 2
  }
}
finally {
  if ($tunnelProc -and -not $tunnelProc.HasExited) {
    try { Stop-Process -Id $tunnelProc.Id -Force -ErrorAction SilentlyContinue } catch {}
  }
  if ($ownedServer -and -not $ownedServer.HasExited) {
    try { Stop-Process -Id $ownedServer.Id -Force -ErrorAction SilentlyContinue } catch {}
  }
}
