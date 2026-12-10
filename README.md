> 请从 https://github.com/WalterSumbon/balatro-ai/releases/latest 下载玩家安装包，按本页为我的 Steam 版 Balatro 配好 Lovely、Steamodded、随包的 BalatroBot 和本地 AI，验证权重加载成功后，告诉我怎样在红牌组开局时启动托管。

# Balatro AI

[English](README.en.md)

让一个在红牌组上训练的强化学习模型接管一局 Balatro。它会选盲注、出牌、弃牌、逛商店、开卡包和使用消耗牌。支持红牌组的全部八种注级，从白注到金注。推理在玩家自己的电脑上运行，使用 CPU 即可。

## 安装

1. 下载 Release 中的 **balatro-ai-player.zip**，解压到可写目录。保留三个目录的相对位置：`Mods`、`RedDeckAI`、`balatro_v4_mod_bundle`。权重已随包提供。[下载玩家包](https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip)
2. 在 Steam 版 Balatro 1.0.1o 上安装 Lovely 和 Steamodded，再将包内的 `Mods/balatrobot` 复制到游戏的 Mods 目录。包内提供 BalatroBot v1.5.2。上游锁步桥接的参考组合是 Lovely 0.9.0 和 Steamodded 1.0.0~BETA-1503a。[Lovely 安装](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded 安装](https://github.com/Steamodded/smods/wiki) · [各平台 Mods 目录](https://coder.github.io/balatrobot/latest/installation/)
3. 安装 Python 3.12 或 3.13。Apple Silicon macOS 随包提供编译好的引擎。Windows、Linux 和 Intel Mac 会从固定提交编译引擎，需先安装 Git、Rust（使用 rustup）及平台 C/C++ 构建工具。首次运行需要网络下载依赖。

在解压目录执行对应命令。第一条会建立独立 Python 环境并安装依赖，显示启动参数后退出。第二条使用包内权重在 CPU 上跑一次推理示例。

| 平台 | 准备推理环境 | 验证权重 |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py --help` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py --help` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

安装 Python 3.12 时，将第一条命令中的 `3.13` 换成 `3.12`。

## 开始托管

用 Lovely 启动游戏，在**全解锁档案**上选红牌组和想玩的注级。停在**第一底注、第一轮小盲注的选择界面**，在解压目录运行：

- macOS / Linux：`python3.13 RedDeckAI/launch.py`
- Windows：`py -3.13 RedDeckAI/launch.py`

终端会逐步显示 AI 的动作。按 Ctrl+C 可停止后续自动操作，已提交的动作会继续完成。下一次接管需要重新开局。游戏通过本机 `127.0.0.1:12346` 与推理端通信。请使用原版规则和全解锁卡池；其他玩法 Mod 或未解锁卡牌会让游戏与引擎的状态产生差异。[桥接兼容条件](https://tylerflar.com/jackdaw-balatro/live)

## 模型表现与验证

| 红牌组 | v4 训练端评测胜率 |
|---|---:|
| 白注 | 96.88% |
| 金注 | 62.11%（512 局） |

当前权重来自训练更新 11800，模型仍在训练。使用本机 Steam 版游戏代码、独立存档和无窗口环境，种子 `REDAIV4` 的白注与金注分别以 259 步和 336 步通关。对这两局的 595 个决策点和 954 次逐牌预览，桥接层与训练引擎的对应特征逐值一致。Steam 图形窗口的完整安装流程和其他平台的安装仍待实测。[模型配置](balatro_v4_mod_bundle/model_config.json)

## 实现

游戏端复用 BalatroBot，Python 端从同种子的 Jackdaw 局面提取模型观测，并在每次执行动作后对照游戏返回的状态。模型使用按最低随机结果计分的逐牌预览。实机动作集合受 BalatroBot 接口限制，包括屏蔽重掷 Boss 和购买后立即使用。[托管代码](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)
