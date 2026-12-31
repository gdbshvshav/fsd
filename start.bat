@echo off
setlocal
set "SELF=%~f0"
cd /d "%~dp0"

rem ===== Auto-update from GitHub (runs every start) =====
rem Everything in this block is read by Windows in one go, so replacing
rem start.bat during the update is safe.
if /i not "%~1"=="--no-update" (
  where git >nul 2>nul || (
    echo Installing Git so FSD can update itself ^(one time^)...
    winget install -e --id Git.Git --silent --accept-package-agreements --accept-source-agreements >nul 2>nul
    set "PATH=%PATH%;%ProgramFiles%\Git\cmd"
  )
  where git >nul 2>nul && (
    if not exist .git (
      git init -q
      git remote add origin https://github.com/gdbshvshav/fsd.git
      echo First update: a GitHub sign-in window may pop up once. Sign in with your GitHub account.
    )
    echo Checking GitHub for updates...
    git fetch -q origin main || echo Couldn't reach GitHub, using what is already downloaded.
    git reset -q --hard origin/main && (
      for /f %%h in ('git rev-parse --short HEAD') do echo Running version %%h.
    )
  ) || echo Git isn't available, skipping updates.
  call "%~f0" --no-update %*
  exit /b
)

rem ===== First-time install =====
if not exist .venv\setup_ok (
  echo First run: installing everything. This takes 5-15 minutes, one time only.
  call setup.bat --from-start
  if not exist .venv\setup_ok (echo Setup didn't finish. Send Claude a screenshot. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat

rem ===== New packages after an update =====
for /f %%h in ('certutil -hashfile requirements.txt MD5 ^| find /v ":"') do set REQHASH=%%h
set OLDHASH=
if exist .venv\req_hash set /p OLDHASH=<.venv\req_hash
if not "%REQHASH%"=="%OLDHASH%" (
  echo Installing new packages from the update...
  python -m pip install -q -r requirements.txt && (echo %REQHASH%> .venv\req_hash)
)

if not exist .env if exist .env.example copy .env.example .env >nul

rem ===== Desktop + Start menu icon (made once; delete it and it stays deleted) =====
if not exist .venv\shortcut_ok (
  powershell -NoProfile -ExecutionPolicy Bypass -File make_shortcut.ps1 && (echo ok> .venv\shortcut_ok)
)

shift
rem ===== Run. Only closing the FSD window ends it; a crash restarts it. =====
set RESTARTS=0
set FSD_LAUNCHER=1
:run
python -m fsd %1 %2 %3 %4 %5
set CODE=%errorlevel%
if %CODE%==0 exit /b 0
rem 10 = an update was downloaded while FSD was open: install it and start again.
if %CODE%==10 "%SELF%" %1 %2 %3 %4 %5
set /a RESTARTS+=1
if %RESTARTS% geq 5 (
  echo FSD crashed 5 times in a row. Send Claude the file data\logs\errors.log
  powershell -NoProfile -Command "Add-Type -AssemblyName PresentationFramework; [void][Windows.MessageBox]::Show('FSD crashed 5 times in a row. Send Claude the file data\logs\errors.log','ERLC FSD')"
  pause
  exit /b 1
)
echo FSD crashed - restarting in 3 seconds. Details: data\logs\errors.log
timeout /t 3 >nul
goto run
