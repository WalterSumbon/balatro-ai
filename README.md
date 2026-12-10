> 请下载 https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip 并按包内 README 为我的 Steam 版 Balatro 安装 Lovely、Steamodded 和本地 AI，验证权重后启动游戏，让我在红牌组牌局内直接切换关闭、手动和托管。

# Balatro AI

[English](README.en.md)

让一个在红牌组上训练的强化学习模型接管一局 Balatro。它会选盲注、出牌、弃牌、逛商店、开卡包和使用消耗牌。支持红牌组的全部八种注级，从白注到金注。推理在玩家自己的电脑上运行，使用 CPU 即可。

## 安装

1. 解压玩家安装包并保留在固定位置，保持 `Mods`、`RedDeckAI` 和 `balatro_v4_mod_bundle` 三个目录相邻。
2. 在 Steam 版 Balatro 1.0.1o 上安装 Lovely 和 Steamodded，再将包内的 `Mods/balatrobot` 复制到游戏的 Mods 目录。包内提供 BalatroBot v1.5.2。上游锁步桥接的参考组合是 Lovely 0.9.0 和 Steamodded 1.0.0~BETA-1503a。[Lovely 安装](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded 安装](https://github.com/Steamodded/smods/wiki) · [各平台 Mods 目录](https://coder.github.io/balatrobot/latest/installation/)
3. 安装 Python 3.12 或 3.13。Apple Silicon macOS 随包提供编译好的引擎。Windows、Linux 和 Intel Mac 会从固定提交编译引擎，需先安装 Git、Rust（使用 rustup）及平台 C/C++ 构建工具。首次运行需要网络下载依赖。

在解压目录执行对应命令。第一条会建立独立 Python 环境并安装依赖，配置游戏内启动器后退出。第二条使用包内权重在 CPU 上跑一次推理示例。

| 平台 | 准备推理环境 | 验证权重 |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

安装 Python 3.12 时，将第一条命令中的 `3.13` 换成 `3.12`。

## 游戏内操作

用 Lovely 启动游戏，在全解锁档案上打开红牌组牌局。点击右上角切换模式，默认关闭。

- **关闭**：隐藏建议，停止自动操作。
- **手动**：只显示 AI 建议。手牌从左到右编号，第一张为 1，由玩家执行动作。
- **托管**：显示同一条建议，稍后自动执行。切回手动或关闭可撤销尚未提交的动作。

推理进程由游戏按需启动。可在已有牌局中切换模式，建议随局面更新。

## TODO

- 加入当前局面的预计通关率。

## 模型表现与验证

| 红牌组 | v4 训练端评测胜率 |
|---|---:|
| 白注 | 96.88% |
| 金注 | 62.11%（512 局） |

当前权重来自训练更新 11800，模型仍在训练。使用本机 Steam 版游戏代码、独立存档和无窗口环境，种子 `REDAIV4` 的白注与金注分别以 259 步和 336 步通关。对这两局的 595 个决策点和 954 次逐牌预览，桥接层与训练引擎的对应特征逐值一致。Steam 图形窗口的完整安装流程和其他平台的安装仍待实测。[模型配置](balatro_v4_mod_bundle/model_config.json)

## 实现

游戏端复用 BalatroBot，游戏内面板读取当前局面并导入 Jackdaw，供 Python 端计算模型观测。模型使用按最低随机结果计分的逐牌预览。实机动作集合受 BalatroBot 接口限制，包括屏蔽重掷 Boss 和购买后立即使用。[托管代码](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)
