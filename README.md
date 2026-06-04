# 基于 PPO 强化学习的四旋翼无人机受限空间自主导航

## 你只需要打开哪个文件

最简单：

```text
一键启动可视化.bat
```

双击后浏览器打开：

```text
http://127.0.0.1:8050
```

这个页面就是最终展示入口，里面能看到：

- PPO 训练效果曲线
- 三维 PPO 实际飞行轨迹
- 三维目标坐标输入
- 起点、目标、每个障碍物的 XYZ 坐标

如果要看实验报告：

```text
report/report.tex
```

如果要接着迭代项目，先看这份当前状态总结：

```text
docs/当前项目状态与后续迭代总结.md
```

## 页面怎么操作

1. 看顶部指标：`历史最好成功率` 是当前保存的最佳模型成绩，`最近评估成功率` 是最后一轮训练后的评估成绩。
2. 在 `1. 坐标控制台` 中直接输入 `X / Y / Z`，再点 `设为目标`。
3. 点 `执行 PPO 预测`：模型会真的执行一回合，这是预测/测试步骤，不是 A* 路径规划。
4. 点 `播放轨迹`：看三维飞行动画；`俯视 / 斜视 / 正视 / 侧视` 只在你主动点击时切换角度。
5. 点 `随机地图` 会换一组障碍物，并在 `地图坐标` 中刷新每个障碍物中心坐标。
6. 看 `本次预测` 结果：只有终点离目标小于 `1.0m` 才算成功到达。
7. `DeepSeek 辅助指令` 会把当前地图坐标、障碍物编号、障碍半径和安全距离一起发给 DeepSeek API。普通指令返回最终目标；“绕着障碍4飞一圈”“先到障碍2旁边再到右上角”这类任务会要求 API 返回多段航点，然后 PPO 按航点逐段执行。

## 坐标怎么看

本项目空间大小是 `20m x 20m x 12m`：

- `X` 表示左右：`X` 越小越靠左，`X` 越大越靠右。
- `Y` 表示前后：`Y` 越小越靠后，`Y` 越大越靠前。
- `Z` 表示高度：`Z` 越小越低，`Z` 越大越高。

如果想飞到某个障碍物附近，先看页面左侧 `地图坐标`：

```text
障碍3 = (9.3, 8.1, 8.9)
```

比如“飞到障碍3正下方一点”，可以把目标设成接近障碍3的 `X/Y`，再把 `Z` 调低一些，例如 `(9.3, 8.1, 6.5)`。这样比自然语言解析稳定。

页面里的 `终点离目标` 是本次 PPO 预测结束时，无人机最后位置到目标点的距离。环境设置的成功半径是 `1.0m`，所以 `终点离目标 <= 1.0m` 才显示成功；否则就说明没有完全到达，可能是碰撞、越界或超时。

页面会默认禁止明显不合理目标。这里的安全距离是：

```text
障碍半径 1.5m + 目标成功半径 1.0m = 2.5m
```

意思是目标点的“成功区域”不能和障碍球体重叠。勾选 `允许失败演示` 后，系统可以播放错误目标的失败过程，用来说明为什么该目标不可行。

## 当前训练进度

截至 2026-05-02，已经从原始 PPO 模型继续训练到约 302.5 万环境步。

- 严格评估设置：固定目标 `[16.0, 16.0, 9.6]`，随机障碍地图，100 回合评估。
- 当前历史最好成功率：`88.0%`。
- 当前历史最好碰撞率：`12.0%`。
- 目标成功率 `95%` 暂未达到，继续单纯增加训练步数的收益已经变小。

如果必须冲到 95% 以上，下一步更合理的是做“观测增强版 PPO”：在状态里加入边界距离、障碍物安全余量、类激光雷达距离等信息，然后重新训练。这样仍然是 PPO 主线，不引入 A* 主流程。

## 自己训练流程

从头训练 PPO：

```powershell
.\.venv\Scripts\python.exe train\train_ppo.py --total-timesteps 300000 --device cpu
```

训练完成后模型会保存到：

```text
models/ppo_drone_final.zip
```

评估当前最佳模型：

```powershell
.\.venv\Scripts\python.exe train\eval_ppo.py --model models\ppo_drone_best.zip --instruction "飞到右上角高处"
```

自动继续训练并尝试冲到 95%：

```powershell
.\.venv\Scripts\python.exe train\auto_train_until_95.py --model models\ppo_drone_best.zip --best-model models\ppo_drone_best.zip --max-rounds 10 --chunk-timesteps 50000 --eval-episodes 100 --target-success 0.95 --device cpu
```

训练记录会写入：

```text
outputs/auto_train_95_metrics.csv
```

可视化页面会读取这个文件更新训练曲线。

## 改进流程

当前模型在严格 100 回合评估下最好约 `88%`，说明继续单纯加步数收益已经变小。更合理的改进顺序是：

1. 先看 `outputs/auto_train_95_metrics.csv`，确认成功率、碰撞率、平均终点距离是否改善。
2. 如果碰撞率高，优先调 `env/reward.py` 里的碰撞惩罚、障碍物接近惩罚和 `env/drone_env.py` 里的安全过滤参数。
3. 如果经常差一点到达，调高进度奖励或成功奖励，但要防止策略为了冲目标而撞障碍。
4. 如果长期卡在 85%-90%，做观测增强版 PPO：给状态加入边界距离、障碍安全余量、类激光雷达距离等信息，然后重新训练。
5. 每次修改环境、奖励或观测后，都重新跑 `auto_train_until_95.py`，不要只看单次页面演示。

DeepSeek 与 PPO 的职责分工：

- DeepSeek：理解自然语言，并基于页面当前地图坐标输出 `target` 或 `waypoints`。
- 本地系统：只做边界、安全距离、航点格式校验，不把“障碍3下方”等语义写死。
- PPO：根据目标或航点执行真实策略 rollout，成功、碰撞、越界、超时都按环境结果显示。

如果想让“绕飞一圈”等特殊动作更稳定，需要把这些多航点任务纳入训练和评估，而不只是让 LLM 生成航点。当前版本已经接好多航点执行接口，下一步应继续做多目标课程训练或课程学习。

## 主要代码文件是干什么的

```text
app/interactive_nav_app.py          最终可视化界面，平时只运行这个
env/drone_env.py                    Gymnasium 三维无人机环境
env/physics.py                      简化无人机运动学
env/reward.py                       PPO 奖励函数
train/train_ppo.py                  从头训练 PPO
train/eval_ppo.py                   单独评估 PPO
train/ppo_iteration_worker.py       短轮继续训练并记录曲线
train/auto_train_until_95.py        自动训练至 95% 成功率
planner/ppo_navigation_service.py   加载 PPO 模型并生成三维飞行轨迹
llm/providers.py                    DeepSeek API 接入，把地图坐标和自然语言转成目标/航点
llm/command_parser.py               自然语言指令解析器
models/ppo_drone_best.zip           当前评估成功率最高的 PPO 模型
models/ppo_drone_final.zip          普通继续训练模型
models/ppo_drone_95plus.zip         历史高成功率模型
models/best/best_model.zip          历史最佳模型
report/report.tex                   实验报告（LaTeX 源文件）
```

## 项目定位

这是课程作业级 PPO 强化学习无人机导航 baseline，不是真实飞控系统。当前重点是展示：

- PPO 怎么训练
- 训练效果怎么变化
- 策略执行时飞行轨迹是什么样
- 失败时为什么失败
- 如何继续迭代优化
