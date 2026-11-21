@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Cai dat xong. Chay run.bat de mo ung dung.
pause
exit /b 0
:fail
echo Cai dat that bai. Kiem tra Python va ket noi Internet.
pause
exit /b 1
