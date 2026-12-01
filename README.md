# WonderDuck 资料仓库

WonderDuck 机器人的教程、源码、训练工程与硬件资料汇总。仓库按「文本 + 训练资产进 git、超大二进制走 Release」的方式组织。

## 目录结构

```
1.教程资料/     使用手册、Studio 说明、强化学习基础、训练与仿真推理、真机部署等 PDF
2.软件工具/     手机 APP、远程桌面客户端、镜像烧录工具、WonderRL
  └ 5 模型训练工程包/wonderduck_rl/   ★ 完整训练工程，clone 即可训练
3.源码资料/     wonderduck-main（Rust 主仓）
4.硬件资料/     扩展板与电源原理图
5.系统镜像/     （镜像本身不进 git，见下）
```

## 训练工程（wonderduck_rl）

`2 软件工具/5 模型训练工程包/wonderduck_rl/` 是 **2026-11-26 快照**的完整工程，基于 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）+ PPO，策略以 50 Hz 训练、导出 ONNX 后部署到真机。

仿真所需的机器人 3D 网格（.obj / .stl / .glb，约 307 MB）、MuJoCo 场景配置（`mujoco/*.xml`）、教师策略与部署权重（`model/`、`teachers/`）**均已入库**，无需额外下载。

### 环境要求

训练走 MuJoCo Warp，**必须有 NVIDIA CUDA GPU**（`pyproject.toml` 锁 `torch==2.9.1`，CUDA 12.9 轮子），另需 [uv](https://docs.astral.sh/uv/)。Python 3.12。

GitHub Actions 的托管 runner 没有 GPU，因此本仓库不在 Actions 上跑训练；训练在本地或云 GPU 机器上进行，本仓库作为代码与资产的单一可信源。

### 快速开始

```bash
cd "2 软件工具/5 模型训练工程包/wonderduck_rl"

# 首次：同步依赖（会下载 torch cu129 等大包，建议设超时）
export UV_HTTP_TIMEOUT=600
uv sync

# 之后所有命令加 --no-sync，避免重复校验环境
uv run --no-sync list-envs     # 应列出 52 个任务，含 Mjlab-Velocity-Flat-Wonderduck
uv run --no-sync pytest tests -q
```

Windows 下的详细步骤见工程内 `PORTABLE_README.md` 与 `WINDOWS.md`。

### 训练产物

`logs/`（47 MB 历史训练记录与中间检查点）不入 git，需要时从 Release 的 `wonderduck-training-kit.zip` 获取。

## 大文件去哪了

git 里保存代码、文档、训练资产。其余二进制在 [Releases](https://github.com/TimothyDing/wonderduck/releases) 页面：

| 资源 | 说明 | 位置 |
|---|---|---|
| `鸭子.stp` | 机械造型文件（STEP，449 MB） | Release `wonderduck-cad-stp.zip` |
| 安卓 APP | WonderBot V2.4.0 | Release `Wonderbot-V2.4.0.apk` |
| WonderRL | Windows 安装包 0.1.32 | Release `WonderRL-0.1.32-windows-x64.exe` |
| 烧录 / 远程工具 | DiskGenius、MobaXterm | Release 附件 |
| 训练产物 | 含 `logs/` 检查点的完整工程包 | Release `wonderduck-training-kit.zip` |
| 系统镜像 | `wonderduck_rk3566_20261118.img`，8.3 GB | **未托管**，需另行获取（超 Release 2 GiB 上限） |

## 关于子模块

`3 源码资料/wonderduck-main` 中的 `.gitmodules` 引用了 `../wonderduck_studio.git` 子模块。该子模块内容未随源码包分发，`extensions/wonderduck_studio` 为空目录；如需完整工程，请自行拉取该子模块仓库。

## 版本说明

`3 源码资料/wonderduck_rl` 曾收录 **2026-11-15** 快照，已被 2026-11-26 版取代并停止跟踪：旧版缺少 `robot_groundcontact.xml` 等 MuJoCo 场景、缺少教师与部署权重，训练能力不完整。
