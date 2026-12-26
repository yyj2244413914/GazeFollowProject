@echo off
chcp 65001 >nul
title GazeFollow 调试模式（仅本机 localhost，无 HTTPS）
cd /d "%~dp0"
echo 调试模式：纯 HTTP + 仅本机访问，手机端摄像头不可用。
echo 用途：在本机浏览器自测页面 / 用「本地视频测试」排练 / 配合 本地视频模拟手机.py。
echo.
python server.py --http-only --no-browser %*
echo.
pause
