# WonderDuck RL 便携工程包

这是一个自包含的 `wonderduck_rl` 工程副本，用于换机器继续训练 / 推理。
**不包含** `.venv`，第一次使用必须先 `uv sync` 重建环境。

## 1. 换机准备

需要：Windows + NVIDIA 显卡（CUDA 12.9/12.8）、[uv](https://docs.astral.sh/uv/)。

先设置两个环境变量（避免 uv 去下载未被托管的 Python、以及大包下载超时）：

```cmd
set UV_PYTHON_PREFERENCE=only-managed
set UV_HTTP_TIMEOUT=600
```

PowerShell 用 `$env:UV_PYTHON_PREFERENCE="only-managed"` / `$env:UV_HTTP_TIMEOUT="600"`。

然后在工程根目录同步依赖（第一次约几分钟，会下载 torch cu129 等大包）：

```cmd
uv sync
```

成功后**全部命令都加 `--no-sync`**，避免每次都做一次环境校验：

```cmd
uv run --no-sync list-envs
```

`list-envs` 能列出 52 个任务、其中含 `Mjlab-Velocity-Flat-Wonderduck`，就说明环境 OK。

## 2. 自检

```cmd
uv run --no-sync list-envs
uv run --no-sync pytest tests -q
```

## 3. 用现成权重做可视推理（viser）

```cmd
uv run --no-sync play Mjlab-Velocity-Flat-Wonderduck --viewer viser --num-envs 1 ^
  --checkpoint-file "logs\rsl_rl\wonderduck_velocity\2026-11-25_18-12-48_walk_v1_resume_shot\model_1000.pt"
```

浏览器打开终端里打印的地址即可。想跑无头/实时仿真就把 `--viewer viser` 换成 `--viewer newton`（或直接省略）。

## 4. 继续训练

从 1000 轮模型续训：

```cmd
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck ^
  --env.scene.num-envs 4096 ^
  --agent.max-iterations 20000 ^
  --agent.run-name walk_v1_resume ^
  --agent.load-run 2026-11-25_18-12-48_walk_v1_resume_shot ^
  --agent.load-checkpoint model_1000.pt ^
  --agent.resume True
```

- `--agent.load-run` 只填目录名（带时间戳前缀，不要写 `logs/rsl_rl/...` 全路径）。
- `--agent.resume` 必须带值，写成裸 `--agent.resume` 会报 `Missing value for argument`。
- 想把课程重置回最小学难度重新升温，设 `MICRODUCK_WARM_START=1`。

## 5. 包内权重（logs/rsl_rl/wonderduck_velocity/）

| run 目录 | 权重 | 说明 |
| --- | --- | --- |
| `2026-11-24_18-42-35_wd_v1` | `model_0.pt`、`model_249.pt` | 早期基线 |
| `2026-11-25_16-28-27_walk_v1` | `model_0/250/500/750/999.pt` | 主行走策略（999 轮） |
| `2026-11-25_18-12-48_walk_v1_resume_shot` | `model_1000.pt` | **最新，1000 轮，推荐用它** |

每个 run 都带 `params/agent.yaml`（策略/PPO 配置）与 `params/env.yaml`（环境配置），
可以据此复现同一套训练设置。其余历史 run 已剔除，包里只保留上述 8 个 `.pt`。

## 6. 其它资产

- `model/`：实机 `robotd` 正在加载的 6 个出厂 ONNX（走/站/坐站/拾取/左右踢球），可直接用 `scripts/infer_policy.py` 回放，见下节。
- `src/mjlab_microduck/wonderduck/robot/wonderduck/`：机器人 MJCF、网格、显示资源（**不要删改**，删了仿真加载会失败）。
- `scripts/`：训练/推理/导出脚本；`docs/`：训练与仿真推理说明；`tests/`：回归测试。

## 6.1 出厂 6 模型一条命令回放

```powershell
uv run --no-sync scripts\infer_policy.py --walking model\velocity.onnx `
    --standing model\standing.onnx --sitstand model\sitstand.onnx `
    --ground-pick model\model.onnx `
    --kick-left model\ball_kick_left.onnx --kick-right model\ball_kick_right.onnx `
    --new-cmd-obs --calibration --delay 1 --vin 8.0 --ground-contacts `
    --scene src\mjlab_microduck\wonderduck\robot\wonderduck\mujoco\scene_groundcontact.xml `
    --lin-vel-x 0.2
```

按键：`UP/DOWN` 速度 · `LEFT/RIGHT` 平移 · `A/E` 转向 · `SPACE` 归零回站立 · `Y` 坐站 · `G` 拾取 · `K/L` 左右踢球 · `P` 随机推力 · `Q` 退出。

`--delay 1`（≈20 ms）与 `--ground-contacts`（Stand 全支撑面 + 自碰撞）这两项不要省：前者缺了倒地后一半姿态爬不起来，后者缺了坐下会后仰倒地、倒地后身体穿地板。

## 7. 常见坑

- 不要漏掉 `UV_PYTHON_PREFERENCE=only-managed`，否则 uv 可能去下载系统 Python 并装不上 CUDA 版 torch。
- 工程要求 Python `>=3.12, <3.13`（`bam` 的约束），别用 3.11 或 3.13。
- Windows 没有 Triton 轮子，`torch.compile` 会全部回退 eager，训练 GPU 打不满、瓶颈在 CPU 派发，属预期现象。
- 路径里有中文或空格时，命令里的引号要保留。
