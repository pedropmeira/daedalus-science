@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOG=%~dp0teste_qwen_log.txt"
set "MODELO=qwen3:8b"
echo Testando Ollama + %MODELO%... aguarde.
echo === Teste Qwen3 %date% %time% === > "%LOG%"
where ollama >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRO: Ollama nao encontrado no PATH. Instale em ollama.com >> "%LOG%"
  goto fim
)
ollama --version >> "%LOG%" 2>&1
echo === modelos instalados === >> "%LOG%"
ollama list >> "%LOG%" 2>&1
ollama list | findstr /i /c:"%MODELO%" >nul
if errorlevel 1 (
  echo Baixando %MODELO% ^(cerca de 5 GB, pode demorar^)...
  echo === baixando %MODELO% === >> "%LOG%"
  ollama pull %MODELO%
  ollama list >> "%LOG%" 2>&1
)
echo === check de conexao === >> "%LOG%"
".venv\Scripts\python.exe" -m daedalus_science check --model %MODELO% >> "%LOG%" 2>&1
:fim
echo === FIM === >> "%LOG%"
type "%LOG%"
echo.
pause
