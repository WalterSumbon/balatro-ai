> Download the player bundle from https://github.com/WalterSumbon/balatro-ai/releases/latest, follow this README to install Lovely, Steamodded, the bundled BalatroBot and the local AI for my Steam copy of Balatro, verify that the weights load, and tell me how to start autoplay on a fresh Red Deck run.

# Balatro AI

[中文](README.md)

A reinforcement learning agent plays a Red Deck run from blind selection through combat, shopping and booster packs. It supports all eight stakes, from White to Gold. Inference runs locally on a CPU.

## Install

1. Download **balatro-ai-player.zip** from the release and extract it to a writable directory. Keep `Mods`, `RedDeckAI` and `balatro_v4_mod_bundle` side by side. The archive includes the weights. [Download the player bundle](https://github.com/WalterSumbon/balatro-ai/releases/latest/download/balatro-ai-player.zip)
2. Install Lovely and Steamodded for Steam Balatro 1.0.1o. Copy the bundled `Mods/balatrobot` directory into the game's Mods directory. The bundle includes BalatroBot v1.5.2. The upstream lockstep bridge uses Lovely 0.9.0 and Steamodded 1.0.0~BETA-1503a as its reference configuration. [Lovely setup](https://github.com/ethangreen-dev/lovely-injector#manual-installation) · [Steamodded setup](https://github.com/Steamodded/smods/wiki) · [Platform-specific Mods directories](https://coder.github.io/balatrobot/latest/installation/)
3. Install Python 3.12 or 3.13. Apple Silicon Macs use the bundled engine wheel. Windows, Linux and Intel Macs build the engine from a pinned commit and require Git, Rust via rustup, and native C/C++ build tools. The first launch downloads dependencies.

Run both commands from the extracted directory. The first installs dependencies into a dedicated environment and prints the launcher options. The second runs CPU inference with the bundled weights.

| Platform | Prepare the environment | Verify the weights |
|---|---|---|
| macOS / Linux | `python3.13 RedDeckAI/launch.py --help` | `RedDeckAI/.venv/bin/python balatro_v4_mod_bundle/inference_example.py` |
| Windows PowerShell | `py -3.13 RedDeckAI/launch.py --help` | `& .\RedDeckAI\.venv\Scripts\python.exe .\balatro_v4_mod_bundle\inference_example.py` |

For Python 3.12, replace `3.13` with `3.12` in the first command.

## Start autoplay

Launch the game with Lovely. On a **fully unlocked profile**, choose the Red Deck and your preferred stake. Leave the game at the **first Small Blind selection screen of Ante 1** and run the launcher from the extracted directory.

- macOS / Linux: `python3.13 RedDeckAI/launch.py`
- Windows: `py -3.13 RedDeckAI/launch.py`

The terminal shows each action. Press Ctrl+C to stop issuing actions. An action already submitted can finish. Start a fresh run to attach again. BalatroBot listens on `127.0.0.1:12346`. Use vanilla gameplay rules and a fully unlocked card pool so the live game and engine stay in sync. [Bridge compatibility](https://tylerflar.com/jackdaw-balatro/live)

## Performance and verification

| Red Deck stake | v4 training-environment evaluation win rate |
|---|---:|
| White | 96.88% |
| Gold | 62.11% across 512 runs |

The bundled checkpoint is training update 11800. Training is ongoing. In separate headless runs using the Steam game's Lua code, the agent won seed `REDAIV4` in 259 actions on White and 336 on Gold. Across those 595 decisions and 954 card-selection previews, corresponding bridge and training-engine features matched exactly. A full install in the graphical Steam game and installs on other platforms still await testing. [Checkpoint configuration](balatro_v4_mod_bundle/model_config.json)

## Implementation

BalatroBot executes actions in the game. The Python controller derives observations from a Jackdaw run with the same seed and compares game state after each action. The model uses per-card score previews with chance rolls set to their lowest outcome. The bridge filters actions that BalatroBot cannot execute, including rerolling the boss and buying and immediately using a consumable. [Controller](RedDeckAI/autoplay.py) · [BalatroBot](https://github.com/coder/balatrobot) · [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)
