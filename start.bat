@echo off
setlocal
cd /d "%~dp0"
if not exist ".eagle2-venv\Scripts\python.exe" goto setup_required
if not exist ".venv\Scripts\python.exe" goto setup_required
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%

:setup_required
echo First-time setup is required. Run setup.ps1 before starting the project.
pause
exit /b 1
