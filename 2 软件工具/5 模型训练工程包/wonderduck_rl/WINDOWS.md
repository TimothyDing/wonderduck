# 在 Windows 上跑这个工程

这个目录是从 `官方\wonderduck_rl`（上游原始包）复制出来的副本，只做了让它在 **Windows + NVIDIA 显卡** 上能装、能训、能回放的改动。上游 `README.md` 的流程是按 Ubuntu/WSL2 写的，这里把它搬到原生 Windows。

## 一共改了 5 处

| 文件 | 改了什么 | 不改会怎样 |
|---|---|---|
| `pyproject.toml` | `[tool.uv.sources] torch` 增加 `sys_platform == 'win32'` → `pytorch-cu128` 索引，并声明该索引 | PyPI 的 win_amd64 torch 轮子是 **CPU 版**（110 MB，CUDA 版约 2.5 GB），`torch.cuda.is_available()` 为 False，mjlab 的 `select_gpus()` 直接 `IndexError` |
| `scripts/infer_policy.py` | `termios`/`tty` 改为非 win32 才导入；win32 用 `msvcrt` 实现方向键与字母键（`_reader_windows`） | 脚本启动即 `ModuleNotFoundError: No module named 'termios'` |
| `src/mjlab_microduck/wonderduck/tasks/velocity/common.py` | 新增 `compiled_or_eager()`；`reused_foot_gap` 不再无条件 `torch.compile` | 首次 step 抛 `torch._inductor.exc.TritonMissing`，训练在 rollout 里崩掉（Triton 没有 Windows 轮子） |
| `src/mjlab_microduck/wonderduck/tasks/velocity/clearance.py` | 同上，`low_edge_motion` 走 `compiled_or_eager()` | 同上 |
| `src/mjlab_microduck/train_cli.py` | 换成带显存自适应的版本：没写 `--env.scene.num-envs` 时按显卡容量算 | 不传就按 mjlab 默认 4096 环境，6 GiB 笔记本直接 OOM |

另外 4 个测试文件跟上游的差别只有 Windows 兼容性（`read_text()` 补 `encoding="utf-8"`、console script trampoline 不再只看前 8 KiB、无 `.git` 时跳过 provenance 断言、新增 `test_torch_compile_fallback.py`）。

## 首次搭建

需要：Windows 10/11、NVIDIA 驱动（`nvidia-smi` 能看到卡）、[uv](https://docs.astral.sh/uv/)。

工程目录里**不要有** `.venv`。这份工程拷给别人时已经把 `.venv`、`wandb/`、`__pycache__` 都清掉了；如果你自己重新装过又想把工程拷走，先删 `.venv`——虚拟环境不能跨机器复制，里面记的是绝对路径，拷过去只会报 `failed to spawn Python child process`。

在工程目录下执行（PowerShell）：

```powershell
$env:UV_PYTHON_PREFERENCE = "only-managed"   # 别让 uv 选中系统里别的 3.12（如办公软件自带）
$env:UV_HTTP_TIMEOUT = "600"                 # 首次要下 torch cu128，约 2.5 GB
uv sync
uv run --no-sync python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
```

Git Bash 里对应写法：

```bash
export PATH="/c/Users/<你>/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed
export UV_HTTP_TIMEOUT=600
uv sync
```

看到 `2.9.1+cu128 True` 才算成功。

## 训练

```bash
export WANDB_MODE=offline          # 日志只落本地 wandb/offline-run-*

# 烟测（先确认流程通）
uv run train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 256 --agent.max_iterations 5

# 正式训练（不写 num-envs 就按显存自动算；这台 3060 Laptop 6 GiB 会选 ~3072）
uv run train Mjlab-Velocity-Flat-Wonderduck --agent.run-name walk_v1 2>&1 | tee train_walk_v1.log
```

显存标定（本项目实测，RTX 3060 Laptop 6 GiB）：**1024 环境 ≈ 2.3 GiB、2048 ≈ 3.4 GiB、3072 ≈ 4.7 GiB**（约 1.2 MiB/环境 + 1.1 GiB 固定开销）。3072 已占 91%，再往上 Windows 会把显存溢出到共享内存（变慢）或直接 OOM。

存档在 `logs/rsl_rl/<任务族>/<时间戳>_<run-name>/model_<轮>.pt`。

## 回放 / 导出

```bash
# 本地 .pt → ONNX
uv run scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
    --checkpoint-file logs/rsl_rl/wonderduck_velocity/<run目录>/model_<轮>.pt \
    --onnx-file walk.onnx

# CPU MuJoCo 键盘驾驶
uv run scripts/infer_policy.py --walking walk.onnx --new-cmd-obs
```

### 验证实机上的 Wonderduck 策略，必须加三个参数

`Model/`、`model-defaults/`、`wonderduck-robot-src/wonderduck/model-current/` 里的
策略都是 Wonderduck 任务训的，跟本仓库的 MicroDuck 默认值不匹配。用默认值跑
（BAM 自带 `xl330/m6` + `kp_fw=200` + microduck STAND2 姿态）会"走不好"：原地磨、
偏航漂、十几秒内摔。正确跑法：

```bash
uv run scripts/infer_policy.py --walking ../Model/velocity.onnx --new-cmd-obs \
    --scene src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene_groundcontact.xml \
    --calibration --lin-vel-x 0.2
```

| 参数 | 作用 |
|---|---|
| `--calibration [JSON]` | 用 ONNX 元数据里那个 `actuator_calibration`（默认就是 `actuators/wonderduck.json`）驱动电机。kt/R/armature 和 `servo_p` 控制律都来自 JSON，`--kp-fw` 默认取 JSON 自己的 `firmware.kp`（15）而不是 200。 |
| `--joint-reference {auto,home,legacy}` | action 偏移与 joint_pos 观测的参考姿态。`auto`（默认）读 ONNX 的 `policy_joint_reference`；`home` 取场景关键帧；`legacy` 强制旧 microduck 姿态。 |
| `--walk-contacts` | 把训练用的行走接触配置套到 `--scene` 上：脚底板当支撑面、上脚壳参与碰撞。原版 `scene_groundcontact.xml` 只让踝壳碰撞。 |
| `--delay MIN MAX` | 单位是**控制步**（20 ms），不是物理步。ONNX 里的 `delay_steps [3,6]` 是 5 ms 物理步 = 15–30 ms，比一个控制步还短，别照抄成 `--delay 3 6`。 |

实测（`Model/velocity.onnx`，指令 +0.2 m/s，20 s，3–5 个随机种子）：加上
`--calibration` 后前进距离从 0.2–0.4 m 提到 **2–3.5 m**、尾段速度 0.24 m/s（对上
指令）、全程不摔；换回旧默认值则偏航漂到 −176°、只在原地磨。

**键盘只有在真正的控制台里才有**：cmd / PowerShell / Windows Terminal 可以；Git Bash（mintty）把 stdin 接成管道，`msvcrt.kbhit()` 拿不到 console handle，脚本会打印警告并禁用按键——这时用 `--lin-vel-x 0.2` / `--ang-vel-z 0.3` 这类参数给固定指令，画面照样能看。

Windows 下 Ctrl+C 是作为字符送进来的，脚本把它映射成 `q`（正常退出路径，CSV 仍会保存）。

## 已知限制

- 云端 HF Jobs（`--hf-jobs`）走 Linux 镜像，与本机无关，能用但用不上这里的分支。
- `duck-body` / `rustypot` 连真机需要对应的 COM 口，本机只做训练与仿真。
- 每次 `uv run` 都会按 `uv.lock` 校订 venv：确认 `pyproject.toml` 里 win32 → cu128 的那一行还在，否则 CUDA 会被悄悄换回 CPU 轮子。
