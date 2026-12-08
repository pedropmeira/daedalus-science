@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "MODELO=qwen3:8b"
set "LOG=%~dp0investigacao_qwen_log.txt"
echo Investigacao do pendulo com %MODELO% em andamento (pode levar 10-20 min)...
echo === Investigacao Qwen3 %date% %time% === > "%LOG%"
".venv\Scripts\python.exe" -m daedalus_science run pendulum --backend ollama --model %MODELO% >> "%LOG%" 2>&1
echo === FIM %date% %time% === >> "%LOG%"
type "%LOG%"
echo.
pause
