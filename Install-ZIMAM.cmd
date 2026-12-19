@echo off
setlocal
cd /d "%~dp0"
echo ZIMAM 2.2.0  -  Windows setup
echo Requires 64-bit Python 3.11 to 3.13, an internet connection and free disk space.
echo Packages are installed into .venv in this folder.
if exist ".venv\Scripts\python.exe" goto install
python -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r zimam-v2\requirements-display.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" setup_models.py
if errorlevel 1 goto failed
echo Ready. Double-click ZIMAM.cmd to open the desktop.
pause
exit /b 0
:failed
echo Setup could not finish. Check the message above and see README.md.
pause
exit /b 1
