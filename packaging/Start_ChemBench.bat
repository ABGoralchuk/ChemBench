@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "BASE_DIR=%~dp0"
if "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR:~0,-1%"

set "NO_UPDATE=0"
for %%A in (%*) do (
    if /i "%%~A"=="--no-update" set "NO_UPDATE=1"
)

set "LOG_FILE=%BASE_DIR%\chembench.log"
echo. >> "%LOG_FILE%"
echo ============================================================ >> "%LOG_FILE%"
echo [%DATE% %TIME%] Запуск ChemBench із каталогу: "%BASE_DIR%" >> "%LOG_FILE%"

REM Визначення каталогу застосунку (портативний режим або режим розробки)
set "APP_DIR=%BASE_DIR%\app"
if not exist "%APP_DIR%\app.py" (
    if exist "%BASE_DIR%\app.py" (
        set "APP_DIR=%BASE_DIR%"
    ) else if exist "%BASE_DIR%\..\app.py" (
        for %%I in ("%BASE_DIR%\..") do set "APP_DIR=%%~fI"
    )
)

REM Крок 1: Автоматичне створення ярлика при першому запуску
if exist "%BASE_DIR%\.first_run_done" goto :after_first_run
echo [%DATE% %TIME%] Перший запуск: створення ярлика на Робочому столі... >> "%LOG_FILE%"
if exist "%BASE_DIR%\Create_Shortcut.bat" (
    call "%BASE_DIR%\Create_Shortcut.bat" --silent >> "%LOG_FILE%" 2>&1
)
echo done> "%BASE_DIR%\.first_run_done"

:after_first_run
REM Крок 2: Автоматичне оновлення при відкритті (якщо не передано --no-update)
if "%NO_UPDATE%"=="1" (
    echo [%DATE% %TIME%] Перевірку оновлень вимкнено прапорцем --no-update. >> "%LOG_FILE%"
    goto :after_update
)
if not exist "%BASE_DIR%\Update_ChemBench.bat" goto :after_update
if not exist "%APP_DIR%\.git" goto :after_update

echo Перевірка оновлень ChemBench...
echo [%DATE% %TIME%] Виклик Update_ChemBench.bat --silent >> "%LOG_FILE%"
call "%BASE_DIR%\Update_ChemBench.bat" --silent >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
    echo [%DATE% %TIME%] Попередження: перевірка оновлень завершилася з помилкою; запуск продовжується. >> "%LOG_FILE%"
)

:after_update
REM Крок 3: Пошук локального Python
set "PY_EXE="
if exist "%BASE_DIR%\python_embed\python.exe" (
    set "PY_EXE=%BASE_DIR%\python_embed\python.exe"
) else if exist "%APP_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%APP_DIR%\.venv\Scripts\python.exe"
) else if exist "%BASE_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%BASE_DIR%\.venv\Scripts\python.exe"
)

if not defined PY_EXE goto :no_python_error
if not exist "%APP_DIR%\app.py" goto :no_app_error

echo [%DATE% %TIME%] Використовується Python: "%PY_EXE%" >> "%LOG_FILE%"
echo [%DATE% %TIME%] Каталог програми: "%APP_DIR%" >> "%LOG_FILE%"

REM Пошук вільного локального TCP-порту, починаючи з 8501
set "PORT=8501"
set "PORT_TMP=%TEMP%\chembench_port_%RANDOM%.tmp"
"%PY_EXE%" -c "import socket; h='127.0.0.1'; exec('for p in range(8501,8601):\n s=socket.socket()\n try:\n  s.bind((h,p)); print(p); break\n except OSError: pass\n finally: s.close()')" > "%PORT_TMP%" 2>> "%LOG_FILE%"
if exist "%PORT_TMP%" (
    for /f "usebackq delims=" %%P in ("%PORT_TMP%") do set "PORT=%%P"
    del /q "%PORT_TMP%" >nul 2>&1
)
if "%PORT%"=="" set "PORT=8501"
set "APP_URL=http://127.0.0.1:%PORT%"

echo Запуск ChemBench на порту %PORT%...
echo [%DATE% %TIME%] Запуск Streamlit на %APP_URL% >> "%LOG_FILE%"

REM Фоновий запуск Streamlit із робочою директорією APP_DIR
set "CB_PY_EXE=%PY_EXE%"
set "CB_APP_DIR=%APP_DIR%"
set "CB_PORT=%PORT%"
set "CB_SRV_OUT=%BASE_DIR%\streamlit_stdout.log"
set "CB_SRV_ERR=%BASE_DIR%\streamlit_stderr.log"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$argsList = @('-m', 'streamlit', 'run', 'app.py', '--server.port', $env:CB_PORT, '--server.address', '127.0.0.1', '--server.headless', 'true', '--browser.gatherUsageStats', 'false', '--server.fileWatcherType', 'none'); Start-Process -FilePath $env:CB_PY_EXE -ArgumentList $argsList -WorkingDirectory $env:CB_APP_DIR -WindowStyle Hidden -RedirectStandardOutput $env:CB_SRV_OUT -RedirectStandardError $env:CB_SRV_ERR"
if errorlevel 1 goto :start_server_error

REM Очікування готовності сервера (до 20 секунд)
echo Очікування готовності локального сервера...
"%PY_EXE%" -c "import time, urllib.request, sys; u='http://127.0.0.1:%PORT%/_stcore/health'; t=time.monotonic()+20.0; exec('while time.monotonic()<t:\n try:\n  r=urllib.request.urlopen(u, timeout=1.5)\n  if r.status==200: sys.exit(0)\n except Exception: pass\n time.sleep(0.4)\nsys.exit(1)')"
if errorlevel 1 (
    echo [%DATE% %TIME%] Попередження: сервер не відповів за 20 с; спроба відкрити вікно програми. >> "%LOG_FILE%"
) else (
    echo [%DATE% %TIME%] Сервер готовий до роботи: %APP_URL%/_stcore/health - OK >> "%LOG_FILE%"
)

REM Пошук браузера для відкриття окремим десктопним вікном (--app=...)
set "BROWSER_EXE="
set "BROWSER_NAME=стандартний браузер"

call :try_browser "Microsoft Edge" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
call :try_browser "Microsoft Edge" "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
call :try_browser "Microsoft Edge" "%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"
if not defined BROWSER_EXE (
    for /f "delims=" %%B in ('where msedge.exe 2^>nul') do call :try_browser "Microsoft Edge" "%%~fB"
)

call :try_browser "Google Chrome" "%ProgramFiles%\Google\Chrome\Application\chrome.exe"
call :try_browser "Google Chrome" "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
call :try_browser "Google Chrome" "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
if not defined BROWSER_EXE (
    for /f "delims=" %%B in ('where chrome.exe 2^>nul') do call :try_browser "Google Chrome" "%%~fB"
)

if defined BROWSER_EXE goto :open_app_window

echo [%DATE% %TIME%] Edge і Chrome не знайдено; відкриття у стандартному браузері: %APP_URL% >> "%LOG_FILE%"
start "" "%APP_URL%"
exit /b 0

:open_app_window
echo [%DATE% %TIME%] Відкриття вікна через %BROWSER_NAME%: %APP_URL% >> "%LOG_FILE%"
start "" "%BROWSER_EXE%" --app=%APP_URL%
exit /b 0

:try_browser
if defined BROWSER_EXE exit /b 0
if exist "%~2" (
    set "BROWSER_EXE=%~2"
    set "BROWSER_NAME=%~1"
)
exit /b 0

:no_python_error
echo Помилка: не знайдено локальний інтерпретатор Python (python_embed\python.exe або .venv\Scripts\python.exe).
echo [%DATE% %TIME%] Помилка: Python не знайдено. >> "%LOG_FILE%"
pause
exit /b 1

:no_app_error
echo Помилка: не знайдено файл app.py у каталозі "%APP_DIR%".
echo [%DATE% %TIME%] Помилка: app.py не знайдено у "%APP_DIR%". >> "%LOG_FILE%"
pause
exit /b 1

:start_server_error
echo Помилка: не вдалося запустити локальний сервер Streamlit.
echo [%DATE% %TIME%] Помилка запуску процесу Streamlit. >> "%LOG_FILE%"
pause
exit /b 1
