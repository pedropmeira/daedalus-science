@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOG=%~dp0instalacao_log.txt"
echo Instalando o Daedalus Science... aguarde (pode levar alguns minutos).
echo === Daedalus Science - instalacao %date% %time% === > "%LOG%"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
echo Python usado: %PY% >> "%LOG%"
%PY% --version >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRO: Python nao encontrado >> "%LOG%"
  goto fim
)
if not exist ".venv\Scripts\python.exe" (
  echo === criando ambiente virtual .venv === >> "%LOG%"
  %PY% -m venv .venv >> "%LOG%" 2>&1
)
echo === pip install -r requirements.txt === >> "%LOG%"
".venv\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG%" 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt >> "%LOG%" 2>&1
echo === testes === >> "%LOG%"
".venv\Scripts\python.exe" -m pytest -q >> "%LOG%" 2>&1
:fim
echo === FIM === >> "%LOG%"
type "%LOG%"
echo.
pause
