@echo off
REM Started by Windows Task Scheduler every evening (task "React Radar daily").
REM Runs daily.py and appends everything it prints to logs\daily-run.log, so a
REM run that happened while nobody was watching can still be read afterwards.
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONIOENCODING=utf-8
REM Tells upload.py nobody is watching: an expired login fails fast instead of
REM opening a browser sign-in that would wait until the task times out.
set REACTRADAR_UNATTENDED=1
REM Local override (e.g. the full python.exe path), kept out of git.
if exist "%~dp0run_daily.local.bat" call "%~dp0run_daily.local.bat"
echo. >> logs\daily-run.log
echo ===== %date% %time% ===== >> logs\daily-run.log
REM Task Scheduler may not see your PATH: set SHORTS_ENGINE_PYTHON to the full
REM path of python.exe if plain "python" isn't found.
if "%SHORTS_ENGINE_PYTHON%"=="" set SHORTS_ENGINE_PYTHON=python
"%SHORTS_ENGINE_PYTHON%" daily.py >> logs\daily-run.log 2>&1
