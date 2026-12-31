# Balatro AI

[简体中文](README.zh-CN.md)

Play all **15 standard decks and eight stakes** with move suggestions or autoplay. Both modes show the estimated chance of winning from the current position. Inference runs locally on CPU.

**[Technical Report (PDF)](docs/tech-report/balatro-rl-tech-report.pdf)** · [LaTeX source, figures, and benchmark data](docs/tech-report/)

## Install

Copy this prompt into your AI agent to install the mod.

```text
Download https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip and follow the bundled README to install Lovely, Steamodded and the local AI for my Steam copy of Balatro, verify the weights, and launch the game so I can switch between Off, Manual and Autoplay and see the estimated win probability on any standard deck.
```

### Manual installation

1. Extract the player bundle to a permanent location and keep `Mods`, `RedDeckAI` and `balatro_v4_mod_bundle` side by side.
2. Install Lovely and Steamodded for Steam Balatro 1.0.1o. Copy the bundled `Mods/balatrobot` directory into the game's Mods directory. The upstream lockstep bridge uses Lovely 0.9.0 and Steamodded 1.0.0~BETA-1503a as its reference configuration. [Lovely setup](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded setup](https://github.com/Steamodded/smods/wiki) · [Platform-specific Mods directories](https://coder.github.io/balatrobot/latest/installation/)
3. Install Python 3.12 or 3.13. The player bundle includes a patched engine wheel for Apple Silicon Macs. Source checkouts without that wheel, Windows, Linux and Intel Macs build the engine from a pinned commit and require Git, Rust via rustup, and native C/C++ build tools. The first launch downloads dependencies.

When upgrading, replace the mod, weights and inference code together and rerun the installer to update the engine.

Run both commands from the extracted directory. The first installs dependencies into a dedicated environment and configures the in-game launcher. The second runs CPU inference with the bundled weights.

| Platform | Prepare the environment | Verify the weights |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

For Python 3.12, replace `3.13` with `3.12` in the first command.

## In-game controls

On macOS with the default Steam library, double-click `启动游戏.command` to launch with Lovely. The mode buttons appear in the upper right during a run. Start a fresh run with the mod loaded, as vanilla saves can lack fields required by Steamodded.

Launch with Lovely and start or resume a standard run on a fully unlocked profile. Use the three buttons at the upper right. The panel follows the game language: Chinese for Chinese locales, English for all others.

- **Off** is the default. Hides the suggestion and stops autoplay.
- **Manual** shows the suggested move and win probability. The player takes every action. Hand positions count from one, left to right.
- **Autoplay** shows the suggestion and executes it after a short delay. Switch modes to cancel a pending move.

The game starts local inference on demand. Switch modes during an existing run to get advice from the current position.

## Model and testing

U33550 uses BF16 EMA weights. A dedicated prediction head estimates the probability of winning from the current position. Its calibration has yet to be evaluated.

Headless tests using the Steam game’s Lua code covered blind selection, first-hand inference and action execution for all 120 deck and stake combinations. A separate Gold Stake Plasma Deck run reached the end of the game. Graphical testing on other platforms is pending.

## Implementation

BalatroBot executes actions in the game. The in-game panel exports the current position to Jackdaw for inference, including when the player resumes a saved run. The model uses per-card score previews from a deterministic reconstruction of the player-visible state, with chance rolls set to their lowest outcome. Hidden identities and the live RNG are excluded from the preview; the model weights are unchanged. See the [regression tests](tests/test_public_preview.py). The bridge filters actions that BalatroBot cannot execute, including rerolling the boss and buying and immediately using a consumable. [Controller](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)

## License and citation

Balatro AI is a personal hobby project. The original code and the U33550 model weights ([`model_ema.pt`](balatro_v4_mod_bundle/model_ema.pt)) published in this repository are released under the [MIT License](LICENSE). You are welcome to use them for personal, research, and commercial purposes, including fine-tuning, distillation, training on generated games or model outputs, developing new applications, and sharing independently written code, experimental results, parameter deltas, or full modified weights. Please retain the applicable copyright and license notices when redistributing covered material.

Third-party components retain their own licenses, including [BalatroBot](Mods/balatrobot/LICENSE) and [Jackdaw](RedDeckAI/LICENSE-Jackdaw). This license covers only material for which the project author has the necessary rights.

When sharing derivative work, please credit the original author, 夏寒(Han Xia), and link to Balatro AI. If you use this project or its model in your research, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{xia2026balatroai,
  author  = {Han Xia},
  title   = {Balatro AI},
  year    = {2026},
  version = {0.3.2},
  url     = {https://github.com/WalterSumbon/balatro-ai}
}
```
