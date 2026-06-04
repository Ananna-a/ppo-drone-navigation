@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 PPO 无人机可视化实验台...
echo 浏览器打开：http://127.0.0.1:8050
.\.venv\Scripts\python.exe app\interactive_nav_app.py
pause
