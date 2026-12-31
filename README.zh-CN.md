# Balatro AI

[English](README.md)

支持原版 **15 个牌组、8 个注级**。AI 可以建议下一步动作，也可以自动选盲注、出牌、弃牌、逛商店和开卡包。手动和托管模式都显示当前局面的预计通关率。推理在本机 CPU 上运行。

**[技术报告（PDF）](docs/tech-report/balatro-rl-tech-report.pdf)** · [LaTeX 源码、图表和评测数据](docs/tech-report/)

## 安装

将下面这段话复制给你的 AI 助手，让它帮你安装。

```text
请下载 https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip 并按包内 README 为我的 Steam 版 Balatro 安装 Lovely、Steamodded 和本地 AI，验证权重后启动游戏，让我在游戏内切换手动建议和托管并查看预计通关率。
```

### 手动安装

1. 解压玩家安装包并保留在固定位置，保持 `Mods`、`RedDeckAI` 和 `balatro_v4_mod_bundle` 三个目录相邻。
2. 在 Steam 版 Balatro 1.0.1o 上安装 Lovely 和 Steamodded，再将包内的 `Mods/balatrobot` 复制到游戏的 Mods 目录。上游锁步桥接的参考组合是 Lovely 0.9.0 和 Steamodded 1.0.0~BETA-1503a。[Lovely 安装](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded 安装](https://github.com/Steamodded/smods/wiki) · [各平台 Mods 目录](https://coder.github.io/balatrobot/latest/installation/)
3. 安装 Python 3.12 或 3.13。Apple Silicon macOS 玩家安装包随包提供修复后的引擎。未附带预编译引擎的源码检出、Windows、Linux 和 Intel Mac 会从固定提交编译引擎，需先安装 Git、Rust（使用 rustup）及平台 C/C++ 构建工具。首次运行需要网络下载依赖。

从旧版升级时，请同时替换 Mod、模型和推理代码，再运行下方安装命令以更新引擎。

在解压目录执行对应命令。第一条会建立独立 Python 环境并安装依赖，配置游戏内启动器后退出。第二条使用包内权重在 CPU 上跑一次推理示例。

| 平台 | 准备推理环境 | 验证权重 |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

安装 Python 3.12 时，将第一条命令中的 `3.13` 换成 `3.12`。

## 游戏内操作

macOS 默认 Steam 安装路径下，双击包内的 `启动游戏.command` 启动 Lovely。进入牌局后，右上角会出现模式按钮。建议从带 Mod 的游戏中新开一局，原版存档可能缺少 Steamodded 需要的字段。

用 Lovely 启动游戏，在全解锁档案上打开任意原版牌组的普通牌局。点击右上角切换模式，默认关闭。面板自动跟随游戏语言设置：中文环境显示中文，其余语言显示英文。

- **关闭**：隐藏建议，停止自动操作。
- **手动**：显示 AI 建议和预计通关率。手牌从左到右编号，第一张为 1，由玩家执行动作。
- **托管**：显示同一条建议，稍后自动执行。切回手动或关闭可撤销尚未提交的动作。

推理进程由游戏按需启动。可在已有牌局中切换模式，建议随局面更新。

## 模型与验证

U33550 使用 BF16 EMA 权重。胜率头根据当前局面预测最终通关概率，随局面更新。预测准确度尚未单独评测。

在使用 Steam 版游戏 Lua 代码的无窗口环境中，全部 120 种牌组和注级组合都通过了盲注选择界面和首手推理测试，并执行了首手动作。另用等离子牌组金注跑完一局。其他平台的图形界面尚待验证。

## 实现

游戏端复用 BalatroBot，游戏内面板读取当前局面并导入 Jackdaw，供 Python 端计算模型观测。模型基于玩家可见信息确定性重建局面，再按最低随机结果计算逐牌预览；估分不读取真实暗牌身份或实机 RNG，模型权重保持不变。参见[回归测试](tests/test_public_preview.py)。实机动作集合受 BalatroBot 接口限制，包括屏蔽重掷 Boss 和购买后立即使用。[托管代码](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)

## 许可证与引用

Balatro AI 是一个个人兴趣项目。本仓库中由作者创作的代码及发布的 U33550 模型权重（[`model_ema.pt`](balatro_v4_mod_bundle/model_ema.pt)）采用 [MIT 许可证](LICENSE)。欢迎用于个人娱乐、科研和商业用途，包括微调、蒸馏、使用自对弈数据或模型输出训练其他模型、二次开发，以及公开独立编写的代码、实验结果、增量参数或完整的微调权重。再分发许可涵盖的材料时，请保留相应的版权声明和许可证。

第三方组件继续遵循其原有许可证，包括 [BalatroBot](Mods/balatrobot/LICENSE) 和 [Jackdaw](RedDeckAI/LICENSE-Jackdaw)。此许可仅涵盖项目作者有权授权的内容。

发布衍生项目时，请注明原作者夏寒(Han Xia)及 Balatro AI 项目链接。如在科研中使用本项目或模型，请引用 [CITATION.cff](CITATION.cff)：

```bibtex
@software{xia2026balatroai,
  author  = {Han Xia},
  title   = {Balatro AI},
  year    = {2026},
  version = {0.3.2},
  url     = {https://github.com/WalterSumbon/balatro-ai}
}
```
