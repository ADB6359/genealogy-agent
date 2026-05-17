@echo off
cd /d "%~dp0\.."
echo.
echo ================================
echo   Genealogy Agent - Push to GitHub
echo ================================
echo.

set /p msg="Commit message: "
if "%msg%"=="" (
    echo [ERROR] Commit message cannot be empty!
    pause
    exit /b 1
)

git add -A
git commit -m "%msg%"
git push -u github master

echo.
echo Done!
pause
