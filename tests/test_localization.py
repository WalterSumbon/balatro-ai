"""Headless language and formatting tests (requires lupa for Lua execution)."""
import sys
import unittest
from pathlib import Path
from lupa import LuaRuntime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RedDeckAI"))
from labels import describe


class LocalizationTests(unittest.TestCase):
    def test_language_selection(self):
        lua = LuaRuntime(unpack_returned_tuples=True)
        locale = lua.execute((ROOT / "Mods/balatrobot/src/lua/red_ai/locale.lua").read_text())
        for language in ("zh", "zh_CN", "zh-TW", "ZH-Hans"):
            strings, key = locale(language)
            self.assertEqual(key, "zh")
            self.assertEqual(list(strings["modes"].values()), ["关闭", "手动", "托管"])
        for language in ("en-us", "de", "ja", "fr", "", None):
            strings, key = locale(language)
            self.assertEqual(key, "en")
            self.assertEqual(list(strings["modes"].values()), ["Off", "Manual", "Autoplay"])

    def test_action_descriptions(self):
        self.assertEqual(describe("play", {"cards": [0, 2]}, "zh"), "出牌 · 手牌 1、3")
        self.assertEqual(describe("play", {"cards": [0, 2]}, "en"), "Play · Hand 1, 3")
        self.assertEqual(describe("pack", {"skip": True}, "en"), "Skip pack")
        self.assertEqual(describe("pack", {"skip": True}, "zh"), "跳过卡包")
        for method in ("select", "skip", "play", "discard", "cash_out", "next_round",
                       "reroll", "buy", "sell", "use", "pack", "rearrange"):
            self.assertTrue(describe(method, {}, "en").isascii())
            self.assertNotEqual(describe(method, {}, "zh"), describe(method, {}, "en"))

    def test_panel_lua_compiles(self):
        lua = LuaRuntime()
        lua.eval("function(source) assert(load(source)) end")(
            (ROOT / "Mods/balatrobot/src/lua/red_ai/panel.lua").read_text())


if __name__ == "__main__":
    unittest.main()
