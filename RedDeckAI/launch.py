"""安装本地推理依赖并配置游戏内启动器。使用 Python 3.12 或 3.13 运行。"""

import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975"
ENGINE_VERSION = "1.3.0+balatro.2"


def run(*args):
    subprocess.run(args, check=True)


def prepare_engine(source):
    """Prepare the pinned upstream source identically for installers and release builds."""
    run("git", "clone", "--no-checkout",
        "https://github.com/TylerFlar/jackdaw-balatro.git", source)
    run("git", "-C", source, "checkout", "--detach", REVISION)
    run("git", "-C", source, "apply", ROOT / "binding.patch")
    shutil.copyfile(
        ROOT.parent / "balatro_v4_mod_bundle/reference/observation.rs",
        source / "crates/jackdaw-env/src/observation.rs",
    )
    shutil.copyfile(
        ROOT.parent / "balatro_v4_mod_bundle/reference/analysis.rs",
        source / "crates/jackdaw-env/src/observation/analysis.rs",
    )
    shutil.copyfile(
        ROOT / "red_deck.rs", source / "crates/jackdaw-env/src/red_deck.rs"
    )
    # Distinguish the patched wheel from the upstream and older Mod wheels.
    metadata = source / "pyproject.toml"
    original = metadata.read_text(encoding="utf-8")
    expected = 'version = "1.3.0"'
    if original.count(expected) != 1:
        raise RuntimeError("Unexpected upstream engine version")
    metadata.write_text(original.replace(expected, f'version = "{ENGINE_VERSION}"'),
                        encoding="utf-8")


def install(python):
    """Install only the current patched engine, plus CPU inference dependencies."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        engine = next(ROOT.glob(f"jackdaw-{ENGINE_VERSION}-*_arm64.whl"), None)
        if engine is not None:
            run(python, "-m", "pip", "install", engine, "torch", "httpx")
            run(python, "-m", "pip", "install", "--force-reinstall", "--no-deps", engine)
            return
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "jackdaw"
        prepare_engine(source)
        run(python, "-m", "pip", "install", source, "torch", "httpx")


def main():
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        sys.exit("请使用 Python 3.12 或 3.13 启动。")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env / ("installed-u33550-" + REVISION + "-" + ENGINE_VERSION)
    if not marker.exists():
        if not python.exists():
            venv.EnvBuilder(with_pip=True).create(env)
        elif subprocess.run([python, "-m", "pip", "--version"]).returncode:
            run(python, "-m", "ensurepip")
        install(python)
        marker.touch()
    if sys.platform == "darwin":
        save = Path.home() / "Library/Application Support/Balatro"
    elif os.name == "nt":
        save = Path(os.environ["APPDATA"]) / "Balatro"
    else:
        save = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "love/Balatro"
    if "--save-dir" in sys.argv:
        save = Path(sys.argv[sys.argv.index("--save-dir") + 1]).expanduser()
    save.mkdir(parents=True, exist_ok=True)
    log = save / "red-ai-worker.log"
    if os.name == "nt":
        command = subprocess.list2cmdline([str(python), str(ROOT / "companion.py")])
        (save / "red-ai-worker.cmd").write_text(
            f'@echo off\n{command} --port %1 >> "{log}" 2>&1\n', encoding="mbcs"
        )
    else:
        command = shlex.join([str(python), str(ROOT / "companion.py")])
        (save / "red-ai-worker.sh").write_text(
            f'#!/bin/sh\nexec {command} --port "$1" >> {shlex.quote(str(log))} 2>&1\n'
        )
    print(f"游戏内 AI 已配置到 {save}")


if __name__ == "__main__":
    main()
