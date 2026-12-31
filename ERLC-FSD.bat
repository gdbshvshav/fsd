@echo off
rem ERLC FSD launcher. Opens the FSD already on this PC, or downloads it the first time.
rem start.bat then installs the newest version from GitHub on every start.
setlocal
title ERLC FSD
set "SAVED=%LOCALAPPDATA%\ERLC-FSD-folder.txt"
set "SELF=%~f0"
set "APP="

rem ---- the copy used last time ----
if exist "%SAVED%" set /p APP=<"%SAVED%"
if defined APP if exist "%APP%\fsd\app.py" if exist "%APP%\start.bat" goto run
set "APP="

rem ---- a copy already on this PC (keeps its settings, learning and installed packages) ----
echo Looking for FSD on this PC...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:SELF); iex $t.Substring($t.LastIndexOf('#FIND'))"
if exist "%SAVED%" set /p APP=<"%SAVED%"
if defined APP goto run

rem ---- first time: download it ----
set "APP=%LOCALAPPDATA%\ERLC-FSD"
echo FSD isn't on this PC yet, downloading it...
where git >nul 2>nul || (
  echo Installing Git ^(one time^)...
  winget install -e --id Git.Git --silent --accept-package-agreements --accept-source-agreements >nul 2>nul
)
where git >nul 2>nul || set "PATH=%PATH%;%ProgramFiles%\Git\cmd"
where git >nul 2>nul || (
  echo Couldn't install Git. Get it from https://git-scm.com/download/win and open this again.
  pause
  exit /b 1
)
echo A GitHub sign-in window may pop up once. Sign in with the account that owns the FSD repo.
if not defined FSD_REPO set "FSD_REPO=https://github.com/gdbshvshav/fsd.git"
git clone -q "%FSD_REPO%" "%APP%"
if not exist "%APP%\start.bat" (
  echo Download failed. Check your internet and the GitHub sign-in, then open this again.
  pause
  exit /b 1
)
>"%SAVED%" echo %APP%

:run
echo Opening FSD from %APP%
"%APP%\start.bat" %*
exit /b

#FIND
$ErrorActionPreference = 'SilentlyContinue'
$places = @(
  @([Environment]::GetFolderPath('Desktop'), 4), @([Environment]::GetFolderPath('MyDocuments'), 4),
  @("$env:USERPROFILE\Desktop", 4), @("$env:USERPROFILE\Downloads", 4), @("$env:USERPROFILE", 1),
  @("$env:LOCALAPPDATA\ERLC-FSD", 0), @("$env:SystemDrive\", 1))
$found = foreach ($p in $places) {
  if ($p[0] -and (Test-Path -LiteralPath $p[0])) {
    Get-ChildItem -LiteralPath $p[0] -Filter start.bat -Recurse -Depth $p[1] -File | ForEach-Object { $_.DirectoryName }
  }
}
# Prefer an installed copy, then the last one used.
$best = $found | Sort-Object -Unique |
  Where-Object { (Test-Path -LiteralPath "$_\fsd\app.py") -and (Test-Path -LiteralPath "$_\setup.bat") } |
  Sort-Object @{e = { Test-Path -LiteralPath "$_\.venv\setup_ok" }; Descending = $true },
              @{e = { (Get-Item -LiteralPath "$_\data").LastWriteTime }; Descending = $true } |
  Select-Object -First 1
if ($best) { [IO.File]::WriteAllText($env:SAVED, $best + "`r`n", [Text.Encoding]::Default) }
