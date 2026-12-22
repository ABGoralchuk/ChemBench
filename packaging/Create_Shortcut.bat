@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"

set "BASE_DIR=%~dp0"
if "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR:~0,-1%"

set "SILENT=0"
for %%A in (%*) do (
    if /i "%%~A"=="--silent" set "SILENT=1"
)

set "CB_TARGET=%BASE_DIR%\Start_ChemBench.bat"
set "CB_WORKDIR=%BASE_DIR%"
set "CB_ICON=%BASE_DIR%\app\assets\chembench.ico,0"
if not exist "%BASE_DIR%\app\assets\chembench.ico" (
    if exist "%BASE_DIR%\assets\chembench.ico" (
        set "CB_ICON=%BASE_DIR%\assets\chembench.ico,0"
    )
)
set "CB_DESC=ChemBench — Інтерактивна хімічна лабораторія"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$desktop = [Environment]::GetFolderPath('Desktop'); $lnk = Join-Path $desktop 'ChemBench.lnk'; $ws = New-Object -ComObject WScript.Shell; $sc = $ws.CreateShortcut($lnk); $sc.TargetPath = $env:CB_TARGET; $sc.WorkingDirectory = $env:CB_WORKDIR; $sc.IconLocation = $env:CB_ICON; $sc.WindowStyle = 7; $sc.Description = $env:CB_DESC; $sc.Save()"
set "ERR=%ERRORLEVEL%"

if not "%ERR%"=="0" goto :shortcut_error

if "%SILENT%"=="0" (
    echo ============================================================
    echo   ChemBench — створення ярлика
    echo ============================================================
    echo Ярлик «ChemBench» успішно створено на Робочому столі.
    echo.
    pause
)
exit /b 0

:shortcut_error
echo Помилка: не вдалося створити ярлик «ChemBench» на Робочому столі (код %ERR%).
if "%SILENT%"=="0" pause
exit /b %ERR%
