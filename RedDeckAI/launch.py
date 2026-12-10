"""安装本地推理依赖后启动托管。使用 Python 3.12 或 3.13 运行。"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975"


def run(*args):
    subprocess.run(args, check=True)


def install(python):
    """在独立环境中安装包含训练观测编码器的 Jackdaw。"""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        engine = next(ROOT.glob("jackdaw-*-arm64.whl"))
        run(python, "-m", "pip", "install", engine, "torch", "httpx")
        return
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "jackdaw"
        run(
            "git",
            "clone",
            "--no-checkout",
            "https://github.com/TylerFlar/jackdaw-balatro.git",
            source,
        )
        run("git", "-C", source, "checkout", "--detach", REVISION)
        run("git", "-C", source, "apply", ROOT / "binding.patch")
        shutil.copyfile(
            ROOT.parent / "balatro_v4_mod_bundle/reference/observation.rs",
            source / "crates/jackdaw-env/src/observation.rs",
        )
        shutil.copyfile(
            ROOT / "red_deck.rs", source / "crates/jackdaw-env/src/red_deck.rs"
        )
        run(python, "-m", "pip", "install", source, "torch", "httpx")


def main():
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        sys.exit("请使用 Python 3.12 或 3.13 启动。")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env / ("installed-" + REVISION)
    if not marker.exists():
        venv.EnvBuilder(with_pip=True).create(env)
        install(python)
        marker.touch()
    os.execv(str(python), [str(python), str(ROOT / "autoplay.py"), *sys.argv[1:]])


if __name__ == "__main__":
    main()
