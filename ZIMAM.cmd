@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto missing
if not exist "zimam\models\water-recovery-y11.npz" goto missing
if not exist "zimam\models\athar-a01.pt" goto missing
if not exist "zimam\models\athar-a02.pt" goto missing
if not exist "zimam-v2\.local\sadeem\S12\selected\dino\model.safetensors" goto missing
start "" ".venv\Scripts\pythonw.exe" -B "zimam\ZIMAM_V2.pyw"
exit /b 0
:missing
echo Run Install-ZIMAM.cmd once before launching ZIMAM.
pause
exit /b 1
