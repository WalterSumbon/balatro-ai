#!/bin/bash
set -e
game_dir="$HOME/Library/Application Support/Steam/steamapps/common/Balatro"
cd "$game_dir"
export BALATROBOT_AUDIO=1
exec /bin/bash ./run_lovely_macos.sh
