@echo off
REM Double-click launcher for make_short.py.
REM
REM %~dp0 is this file's own folder, so the cd is always right no matter where
REM the shortcut is called from. That was the one step that kept going wrong.
cd /d "%~dp0"

python make_short.py %*

echo.
echo ----------------------------------------------------------------
echo Finished. Close this window when you are done reading.
echo ----------------------------------------------------------------
pause
