@echo off
chcp 65001 >nul
title GazeFollow 跨端实时演示服务器
cd /d "%~dp0"
echo [1/2] 检查依赖（已装则跳过联网）...
python -c "import websockets, qrcode, PIL, cryptography" >nul 2>&1
if errorlevel 1 (
    echo 正在安装缺失依赖...
    python -m pip install -r requirements.txt --quiet --disable-pip-version-check
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络或 Python 环境。
        pause
        exit /b 1
    )
)
echo [2/2] 启动服务器（本窗口保持打开，关闭即停止）...
echo.
python server.py %*
echo.
pause
