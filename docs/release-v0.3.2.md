## v0.3.2 · 暗牌估分修复 / Hidden-card preview fix

- 修复 [Issue #1](https://github.com/WalterSumbon/balatro-ai/issues/1)：逐牌估分从玩家可见信息确定性重建模拟局面，隔离真实暗牌身份、暗置小丑牌、牌库顺序和实机 RNG；STOP 与候选牌使用同一模拟局面。保留原有合法动作掩码及 12 维特征接口。
- 游戏内 AI 面板自动跟随 Balatro 语言设置：简体或繁体中文环境显示中文，其余默认英文。按钮、动作建议、胜率和状态提示均支持双语。
- 推理引擎版本更新，升级时会自动重新安装引擎；U33550 模型权重保持不变。

回归测试覆盖暗牌互换、暗置小丑牌、Baron 持牌加成、牌库顺序、实机 RNG、明牌估分和 U33550 实际推理的一致性。模型历史训练中的潜在偏差与整体通关率变化仍有待进一步评估。

**升级：** 下载下方玩家安装包，替换 Mod 及推理目录，并重新运行 README 中的安装命令。Apple Silicon 安装包包含修复后的引擎 wheel。

---

- Fixes [Issue #1](https://github.com/WalterSumbon/balatro-ai/issues/1): score previews use a deterministic reconstruction of public information, excluding the true hidden cards, face-down Jokers, draw order and live RNG. STOP and candidate cards share the same hypothetical game; legal masks and the 12-feature interface are preserved.
- The AI panel follows Balatro's language setting. Chinese locales display Chinese; every other locale defaults to English. Mode buttons, move suggestions, win probability and status messages are bilingual.
- The patched engine is reinstalled on upgrade. U33550 model weights are unchanged.

Regression tests cover hidden swaps, face-down Jokers, Baron, draw order, RNG, visible scoring and actual U33550 inference. Historical training bias and overall win-rate changes remain to be evaluated.

**Upgrade:** Download the player bundle below, replace the mod and inference directories, then rerun the installer as described in the README. The Apple Silicon bundle includes the patched engine wheel.
