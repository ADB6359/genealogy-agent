@echo off
cd /d "%~dp0"
echo.
echo ================================
echo   Genealogy Agent - Push to Gitee
echo ================================
echo.

if not exist ".git" (
    echo [First Run] Initializing...
    git init

    echo [First Run] Creating .gitignore...
    (
        echo config.py
        echo hf_cache/
        echo __pycache__/
        echo *.faiss
        echo zupuagent/
        echo 原始族谱数据/
        echo 族谱数据识别后/
    ) > .gitignore

    echo [First Run] Adding remote...
    git remote add origin https://gitee.com/ADB_gitee/genealogy-agent.git
)

git add .
git commit -m "feat: genealogy agent web version"
git push -u origin master

echo.
echo Done!
pause