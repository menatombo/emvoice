@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "ENV_DIR=%~dp0.env"
set "PYTHON=%ENV_DIR%\python.exe"
set "LIBROSA_DATA_DIR=%~dp0models\librosa"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%~dp0"

if not exist "%PYTHON%" (
    echo Could not find conda env Python at "%PYTHON%"
    pause
    exit /b 1
)

if not exist "%LIBROSA_DATA_DIR%" (
    echo Local librosa audio is missing. Downloading into models\librosa ...
    "%PYTHON%" "%~dp0scripts\download_models.py"
    if errorlevel 1 (
        echo Model download failed.
        pause
        exit /b 1
    )
)

"%PYTHON%" "%~dp0gui\app.py"
if errorlevel 1 (
    echo GUI exited with an error.
    pause
    exit /b 1
)
