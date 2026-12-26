@echo off
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "OMP_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
"%HERE%python\python.exe" -X utf8 "%HERE%web_server.py" --open %*
if "%~1"=="" pause
endlocal
