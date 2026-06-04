@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在继续训练 PPO 模型，每轮 8000 步，训练后会自动写入曲线数据...
.\.venv\Scripts\python.exe train\ppo_iteration_worker.py --iterations 3 --timesteps 8000 --eval-episodes 8
echo 训练完成。重新打开或刷新可视化页面查看曲线变化。
pause
