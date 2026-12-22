@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "BASE_DIR=%~dp0"
if "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR:~0,-1%"

set "SILENT=0"
for %%A in (%*) do (
    if /i "%%~A"=="--silent" set "SILENT=1"
)

set "APP_DIR=%BASE_DIR%\app"
set "GIT_EXE="
if exist "%BASE_DIR%\mingit\cmd\git.exe" (
    set "GIT_EXE=%BASE_DIR%\mingit\cmd\git.exe"
) else (
    where git >nul 2>&1
    if not errorlevel 1 set "GIT_EXE=git"
)

if not defined GIT_EXE goto :skip_no_git
if not exist "%APP_DIR%\.git" goto :skip_no_repo

REM Швидка перевірка доступності GitHub (таймаут 3 секунди)
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $c = New-Object System.Net.Sockets.TcpClient; $ar = $c.BeginConnect('github.com', 443, $null, $null); if ($ar.AsyncWaitHandle.WaitOne(3000, $false) -and $c.Connected) { $c.EndConnect($ar); $c.Close(); exit 0 } else { $c.Close(); exit 1 } } catch { exit 1 }"
if errorlevel 1 goto :offline_exit

set "OLD_VER=невідома"
if exist "%APP_DIR%\version.txt" (
    for /f "usebackq delims=" %%V in ("%APP_DIR%\version.txt") do set "OLD_VER=%%V"
)

set "OLD_REQ_HASH="
set "CB_REQ=%APP_DIR%\requirements.txt"
set "HASH_TMP=%TEMP%\cb_req_old_%RANDOM%.tmp"
if exist "%CB_REQ%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath $env:CB_REQ).Hash" > "%HASH_TMP%" 2>nul
    if exist "%HASH_TMP%" (
        for /f "usebackq delims=" %%H in ("%HASH_TMP%") do set "OLD_REQ_HASH=%%H"
        del /q "%HASH_TMP%" >nul 2>&1
    )
)

echo Перевірка оновлень ChemBench (поточна версія: %OLD_VER%)...
pushd "%APP_DIR%"
if errorlevel 1 goto :pushd_error

"%GIT_EXE%" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=5 fetch origin main
if errorlevel 1 goto :fetch_error

set "NEW_COMMITS=0"
set "CNT_TMP=%TEMP%\cb_cnt_%RANDOM%.tmp"
"%GIT_EXE%" rev-list --count HEAD..origin/main > "%CNT_TMP%" 2>nul
if exist "%CNT_TMP%" (
    for /f "usebackq delims=" %%C in ("%CNT_TMP%") do set "NEW_COMMITS=%%C"
    del /q "%CNT_TMP%" >nul 2>&1
)

if "%NEW_COMMITS%"=="0" goto :up_to_date
if "%NEW_COMMITS%"=="" goto :up_to_date

echo Знайдено нові коміти (%NEW_COMMITS%). Завантаження оновлень...
"%GIT_EXE%" pull --ff-only origin main
if errorlevel 1 goto :pull_error

set "NEW_VER=%OLD_VER%"
if exist "%APP_DIR%\version.txt" (
    for /f "usebackq delims=" %%V in ("%APP_DIR%\version.txt") do set "NEW_VER=%%V"
)

set "NEW_REQ_HASH="
set "HASH_TMP=%TEMP%\cb_req_new_%RANDOM%.tmp"
if exist "%CB_REQ%" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath $env:CB_REQ).Hash" > "%HASH_TMP%" 2>nul
    if exist "%HASH_TMP%" (
        for /f "usebackq delims=" %%H in ("%HASH_TMP%") do set "NEW_REQ_HASH=%%H"
        del /q "%HASH_TMP%" >nul 2>&1
    )
)

if not "%OLD_REQ_HASH%"=="%NEW_REQ_HASH%" (
    call :install_requirements
)

REM Безпечна синхронізація оновлених скриптів з app\packaging у корінь BASE_DIR
set "CB_APP_DIR=%APP_DIR%"
set "CB_BASE_DIR=%BASE_DIR%"
set "CB_SILENT=%SILENT%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$src = Join-Path $env:CB_APP_DIR 'packaging'; $dst = $env:CB_BASE_DIR; if (Test-Path -LiteralPath $src) { $sc = Join-Path $src 'Create_Shortcut.bat'; if (Test-Path -LiteralPath $sc) { Copy-Item -LiteralPath $sc -Destination (Join-Path $dst 'Create_Shortcut.bat') -Force }; Get-ChildItem -LiteralPath $src -Filter '*.txt' -File | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dst $_.Name) -Force }; if ($env:CB_SILENT -eq '0') { $st = Join-Path $src 'Start_ChemBench.bat'; if (Test-Path -LiteralPath $st) { Copy-Item -LiteralPath $st -Destination (Join-Path $dst 'Start_ChemBench.bat') -Force } } }"

echo Оновлено до версії %NEW_VER%!
popd
if "%SILENT%"=="0" pause
exit /b 0

:install_requirements
set "PY_EXE="
if exist "%BASE_DIR%\python_embed\python.exe" (
    set "PY_EXE=%BASE_DIR%\python_embed\python.exe"
) else if exist "%APP_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%APP_DIR%\.venv\Scripts\python.exe"
)
if not defined PY_EXE (
    echo Попередження: локальний Python не знайдено, пропускаємо встановлення пакетів.
    exit /b 0
)
echo Файл requirements.txt змінився. Оновлення залежностей Python...
"%PY_EXE%" -m pip install --no-warn-script-location -r "%APP_DIR%\requirements.txt"
exit /b 0

:skip_no_git
echo Попередження: Git не знайдено — перевірку оновлень пропущено.
if "%SILENT%"=="0" pause
exit /b 0

:skip_no_repo
echo Попередження: репозиторій app\.git не знайдено — перевірку оновлень пропущено.
if "%SILENT%"=="0" pause
exit /b 0

:offline_exit
echo Офлайн-режим: перевірку оновлень пропущено
if "%SILENT%"=="0" pause
exit /b 0

:pushd_error
echo Помилка: не вдалося перейти до каталогу "%APP_DIR%".
if "%SILENT%"=="0" pause
exit /b 1

:fetch_error
echo Попередження: не вдалося отримати оновлення з GitHub. Запуск продовжується з локальною версією.
popd
if "%SILENT%"=="0" pause
exit /b 1

:up_to_date
echo У вас встановлена найновіша версія ChemBench (%OLD_VER%)
popd
if "%SILENT%"=="0" pause
exit /b 0

:pull_error
echo Помилка: не вдалося застосувати оновлення (можливі локальні зміни або конфлікт).
popd
if "%SILENT%"=="0" pause
exit /b 1
