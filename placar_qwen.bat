@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOG=%~dp0placar_qwen_log.txt"
echo Placar Qwen3 8b (todos os problemas, 2 sementes, pode levar 30-60 min) (a janela fica parada enquanto roda)...
echo === Placar Qwen3 8b (todos os problemas, 2 sementes, pode levar 30-60 min) %date% %time% === > "%LOG%"
".venv\Scripts\python.exe" -m daedalus_science bench --backend ollama --model qwen3:8b --seeds 0 1 >> "%LOG%" 2>&1
echo === FIM %date% %time% === >> "%LOG%"
type "%LOG%"
echo.
pause
