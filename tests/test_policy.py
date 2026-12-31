"""Run the released U33550 model through the actual in-game companion path."""
import sys
import unittest
from pathlib import Path

import torch
from jackdaw.core import Game

from test_public_preview import position, swap_identity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RedDeckAI"))
from companion import BUNDLE, BalatroV4Agent, next_move


class PolicyTests(unittest.TestCase):
    def test_hidden_swap_action(self):
        torch.set_num_threads(1)
        agent = BalatroV4Agent(BUNDLE)
        snapshot = position("NOLEAK_TEST_2026").to_dict()
        snapshot["areas"]["hand"][0]["facing"] = "back"
        original = Game.from_dict(snapshot)

        def decision(game):
            agent.reset_episode()
            action, memory, probability = next_move(agent, game, 8, (0, None))
            return game.bot_request(action), memory, probability, agent.prev_ctx.clone()

        baseline = decision(original)
        for deck_index in range(40):
            variant = Game.from_dict(swap_identity(snapshot, 0, deck_index))
            result = decision(variant)
            self.assertEqual(baseline[:3], result[:3], f"deck card {deck_index}")
            torch.testing.assert_close(baseline[3], result[3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
