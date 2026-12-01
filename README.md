# WonderDuck 资料仓库

WonderDuck 机器人的教程、源码与硬件资料汇总。仓库按「文本进 git、二进制走 Release」的方式组织，避免把大文件塞进版本历史。

## 目录结构

```
1.教程资料/     使用手册、Studio 说明、强化学习基础、训练与仿真推理、真机部署等 PDF
2.软件工具/     手机 APP、远程桌面客户端、镜像烧录工具、WonderRL
3.源码资料/     wonderduck-main（Rust 主仓）、wonderduck_rl（强化学习训练代码）
4.硬件资料/     扩展板与电源原理图
5.系统镜像/     （镜像本身不进 git，见下）
```

## 大文件去哪了

git 历史里只保存代码、文档和原理图。二进制资源统一在 [Releases](https://github.com/TimothyDing/wonderduck/releases) 页面下载：

| 资源 | 说明 | 位置 |
|---|---|---|
| `鸭子.stp` | 机械造型文件（STEP） | Release 附件 `wonderduck-cad-stp.zip` |
| 3D 网格与模型权重 | `src/` 下的 .obj / .stl / .glb / .pt / .onnx，约 658 MB | Release 附件 `wonderduck-3d-assets.zip` |
| 模型训练工程包 | 含 `model/` 权重与 `logs/` | Release 附件 `wonderduck-training-kit.zip` |
| 安卓 APP | WonderBot V2.4.0 | Release 附件 `Wonderbot-V2.4.0.apk` |
| WonderRL | Windows 安装包 0.1.32 | Release 附件 `WonderRL-0.1.32-windows-x64.exe` |
| 烧录 / 远程工具 | DiskGenius、MobaXterm | Release 附件 |
| 系统镜像 | `wonderduck_rk3566_20261118.img`，8.3 GB | 需另行获取（超出 Release 2 GiB 上限） |

## 还原完整工作区

克隆后，把 3D 资产解压回源码目录即可得到可运行的仿真训练环境：

```bash
git clone git@github.com:TimothyDing/wonderduck.git
cd wonderduck
gh release download v1.0.0 -p 'wonderduck-3d-assets.zip'
unzip wonderduck-3d-assets.zip -d "3 源码资料/wonderduck_rl"
```

## 关于子模块

`3 源码资料/wonderduck-main` 中的 `.gitmodules` 引用了 `../wonderduck_studio.git` 子模块。该子模块内容未随源码压缩包分发，`extensions/wonderduck_studio` 目录为空；如需完整工程，请自行拉取该子模块仓库。
