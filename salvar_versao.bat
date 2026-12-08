@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "LOG=%~dp0salvar_log.txt"
echo === Salvar versao %date% %time% === > "%LOG%"
echo Rodando os testes antes de salvar (1-2 min)...
".venv\Scripts\python.exe" -m pytest -q >> "%LOG%" 2>&1
if errorlevel 1 goto falhou
echo Testes OK.
set "MSG="
set /p "MSG=Descreva a mudanca em poucas palavras: "
if "%MSG%"=="" set "MSG=Atualizacao do Daedalus Science"
git add -A >> "%LOG%" 2>&1
git commit -m "%MSG%" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_014rQ4qotK9PW6kLtuJbpgqj" >> "%LOG%" 2>&1
git push >> "%LOG%" 2>&1
if errorlevel 1 echo FALHOU O PUSH - veja o log. >> "%LOG%"
echo === situacao === >> "%LOG%"
git log --oneline -3 >> "%LOG%" 2>&1
git status --short >> "%LOG%" 2>&1
goto fim
:falhou
echo TESTES FALHARAM - nada foi salvo. Veja o log acima. >> "%LOG%"
:fim
echo === FIM === >> "%LOG%"
type "%LOG%"
echo.
pause
