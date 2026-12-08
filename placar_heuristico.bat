@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOG=%~dp0placar_heuristico_log.txt"
echo Placar heuristico (todos os problemas, 3 sementes) (a janela fica parada enquanto roda)...
echo === Placar heuristico (todos os problemas, 3 sementes) %date% %time% === > "%LOG%"
".venv\Scripts\python.exe" -m daedalus_science bench --backend heuristic --seeds 0 1 2 >> "%LOG%" 2>&1
echo === FIM %date% %time% === >> "%LOG%"
type "%LOG%"
echo.
pause
