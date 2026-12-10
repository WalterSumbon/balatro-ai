> Download https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip and follow the bundled README to install Lovely, Steamodded and the local AI for my Steam copy of Balatro, verify the weights, and launch the game so I can switch between Off, Manual and Autoplay during a Red Deck run.

# Balatro AI

[中文](README.md)

A reinforcement learning agent plays a Red Deck run from blind selection through combat, shopping and booster packs. It supports all eight stakes, from White to Gold. Inference runs locally on a CPU.

## Install

1. Extract the player bundle to a permanent location and keep `Mods`, `RedDeckAI` and `balatro_v4_mod_bundle` side by side.
2. Install Lovely and Steamodded for Steam Balatro 1.0.1o. Copy the bundled `Mods/balatrobot` directory into the game's Mods directory. The bundle includes BalatroBot v1.5.2. The upstream lockstep bridge uses Lovely 0.9.0 and Steamodded 1.0.0~BETA-1503a as its reference configuration. [Lovely setup](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded setup](https://github.com/Steamodded/smods/wiki) · [Platform-specific Mods directories](https://coder.github.io/balatrobot/latest/installation/)
3. Install Python 3.12 or 3.13. Apple Silicon Macs use the bundled engine wheel. Windows, Linux and Intel Macs build the engine from a pinned commit and require Git, Rust via rustup, and native C/C++ build tools. The first launch downloads dependencies.

Run both commands from the extracted directory. The first installs dependencies into a dedicated environment and configures the in-game launcher. The second runs CPU inference with the bundled weights.

| Platform | Prepare the environment | Verify the weights |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

For Python 3.12, replace `3.13` with `3.12` in the first command.

## In-game controls

Launch with Lovely and open a Red Deck run on a fully unlocked profile. Use the three buttons at the upper right.

- **关闭 (Off)** is the default. Hides the suggestion and stops autoplay.
- **手动 (Manual)** shows the suggested move. The player takes every action. Hand positions count from one, left to right.
- **托管 (Autoplay)** shows the suggestion and executes it after a short delay. Switch modes to cancel a pending move.

The game starts local inference on demand. Switch modes during an existing run to get advice from the current position.

## TODO

- Estimate the chance of winning from the current position.

## Performance and verification

| Red Deck stake | v4 training-environment evaluation win rate |
|---|---:|
| White | 96.88% |
| Gold | 62.11% across 512 runs |

The bundled checkpoint is training update 11800. Training is ongoing. In separate headless runs using the Steam game's Lua code, the agent won seed `REDAIV4` in 259 actions on White and 336 on Gold. Across those 595 decisions and 954 card-selection previews, corresponding bridge and training-engine features matched exactly. A full install in the graphical Steam game and installs on other platforms still await testing. [Checkpoint configuration](balatro_v4_mod_bundle/model_config.json)

## Implementation

BalatroBot executes actions in the game. The in-game panel exports the current position to Jackdaw for inference, including when the player resumes a saved run. The model uses per-card score previews with chance rolls set to their lowest outcome. The bridge filters actions that BalatroBot cannot execute, including rerolling the boss and buying and immediately using a consumable. [Controller](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)
