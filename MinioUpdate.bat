@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%HERE%python\python.exe" (
  echo [Minio AI] Не найден встроенный Python: "%HERE%python\python.exe"
  if "%~1"=="" pause
  exit /b 1
)
"%HERE%python\python.exe" -X utf8 "%HERE%updater.py" %*
set "RC=%ERRORLEVEL%"
if "%~1"=="" pause
endlocal & exit /b %RC%
