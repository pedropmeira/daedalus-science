@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "LOG=%~dp0github_log.txt"
set "REPO=https://github.com/pedropmeira/daedalus-science.git"
echo Enviando o projeto para o GitHub...
echo === Envio para o GitHub %date% %time% === > "%LOG%"
where git >> "%LOG%" 2>&1
if errorlevel 1 goto semgit
git --version >> "%LOG%" 2>&1
if not exist ".git" git init -b main >> "%LOG%" 2>&1
git config user.name >nul 2>&1 || git config user.name "Matheus Rios"
git config user.email >nul 2>&1 || git config user.email "matheussrios92@users.noreply.github.com"
echo === commit === >> "%LOG%"
git add -A >> "%LOG%" 2>&1
git commit -m "Daedalus Science v0.2 - laboratorio cientifico computacional autonomo" -m "Ciclo de investigacao com verificacao dimensional, ajuste, previsao fora da amostra e refutacao; bancadas pendulo e Kepler; backends heuristico, Ollama (Qwen3), Anthropic e OpenAI; diagnostico de escala e reparo dimensional; placar de validacao; scripts .bat; 32 testes." -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_014rQ4qotK9PW6kLtuJbpgqj" >> "%LOG%" 2>&1
git remote get-url origin >nul 2>&1 || git remote add origin %REPO%
echo === push === >> "%LOG%"
git push -u origin main >> "%LOG%" 2>&1
if errorlevel 1 echo FALHOU O PUSH - confira se o repositorio vazio pedropmeira/daedalus-science existe e se a conta logada tem acesso. >> "%LOG%"
goto status
:semgit
echo ERRO: Git nao encontrado no Windows. Instale em git-scm.com e rode de novo. >> "%LOG%"
goto fim
:status
echo === situacao === >> "%LOG%"
git remote -v >> "%LOG%" 2>&1
git log --oneline -3 >> "%LOG%" 2>&1
git status --short >> "%LOG%" 2>&1
:fim
echo === FIM === >> "%LOG%"
type "%LOG%"
echo.
pause
