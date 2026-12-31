"""Regression tests against the actual patched Jackdaw Python binding."""
import copy
import math
import unittest

from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind


def position(seed):
    game = Game.new("b_red", 8, seed)
    game.step(SelectBlind())
    return game


def swap_identity(snapshot, hand_index, deck_index):
    variant = copy.deepcopy(snapshot)
    hand = variant["areas"]["hand"][hand_index]
    deck = variant["areas"]["deck"][deck_index]
    for key in ("front", "base"):
        hand[key], deck[key] = deck[key], hand[key]
    return variant


def pointer(game, prefix):
    # Use the same entry points, padding and action ID as autoplay.decide.
    _, counts, _ = game._g.red_deck_observation()
    widths = [max(n, 1) for n in counts]
    game._g.red_deck_masks(widths)
    return game._g.red_deck_pointer(0, 0, widths, list(prefix))


class PublicPreviewTests(unittest.TestCase):
    def assert_same_pointer(self, original, variant, prefixes):
        self.assertEqual(original.player_view(0), variant.player_view(0))
        original_hash, variant_hash = original.state_hash(), variant.state_hash()
        self.assertNotEqual(original_hash, variant_hash)
        for prefix in prefixes:
            expected = pointer(original, prefix)
            actual = pointer(variant, prefix)
            self.assertEqual(expected, actual, f"pointer prefix {prefix}")
            self.assertTrue(any(expected[2][i] for i in range(0, len(expected[2]), 12)),
                            "score preview must be populated, not silently disabled")
        self.assertEqual(original.state_hash(), original_hash)
        self.assertEqual(variant.state_hash(), variant_hash)

    def test_hidden_card_swaps(self):
        snapshot = position("NOLEAK_TEST_2026").to_dict()
        snapshot["areas"]["hand"][0]["facing"] = "back"
        original = Game.from_dict(snapshot)
        for deck_index in range(40):
            variant = Game.from_dict(swap_identity(snapshot, 0, deck_index))
            self.assert_same_pointer(original, variant, [(), (0,), (1,), (0, 2), (1, 2, 3)])

    def test_unselected_hidden_king_with_baron(self):
        game = position("BARON_0")
        game.debug_add("j_baron")
        snapshot = game.to_dict()
        hidden_index = next(i for i, c in enumerate(snapshot["areas"]["hand"])
                            if c["base"]["value"] != "King")
        deck_index = next(i for i, c in enumerate(snapshot["areas"]["deck"])
                          if c["base"]["value"] == "King")
        snapshot["areas"]["hand"][hidden_index]["facing"] = "back"
        original = Game.from_dict(snapshot)
        variant = Game.from_dict(swap_identity(snapshot, hidden_index, deck_index))
        visible = next(i for i in range(len(snapshot["areas"]["hand"])) if i != hidden_index)
        self.assert_same_pointer(original, variant, [(), (visible,), (hidden_index,)])

    def test_hidden_jokers(self):
        game = position("JOKER_TEST")
        game.debug_add("j_joker")
        game.debug_add("j_jolly")
        snapshot = game.to_dict()
        jokers = snapshot["areas"]["jokers"]
        for joker in jokers:
            joker["facing"] = "back"
        variant = copy.deepcopy(snapshot)
        cards = variant["areas"]["jokers"]
        first, second = cards[0]["sort_id"], cards[1]["sort_id"]
        cards.reverse()
        cards[0]["sort_id"], cards[1]["sort_id"] = first, second
        self.assert_same_pointer(Game.from_dict(snapshot), Game.from_dict(variant),
                                 [(), (0,), (0, 1)])

    def test_draw_order(self):
        snapshot = position("DRAW_TEST").to_dict()
        variant = copy.deepcopy(snapshot)
        variant["areas"]["deck"].reverse()
        self.assert_same_pointer(Game.from_dict(snapshot), Game.from_dict(variant),
                                 [(), (0,), (1, 3)])

    def test_live_rng_is_excluded(self):
        snapshot = position("RNG_TEST").to_dict()
        variant = copy.deepcopy(snapshot)
        variant["rng"]["streams"] = {key: 0.1234 for key in variant["rng"]["streams"]}
        self.assert_same_pointer(Game.from_dict(snapshot), Game.from_dict(variant),
                                 [(), (0,), (1, 3)])

    def test_visible_scoring(self):
        # Check actual normalized score dimensions in ordinary visible hands.
        game = position("VISIBLE_TEST")
        mask, stop, preview = pointer(game, ())
        self.assertFalse(stop)
        for i, legal in enumerate(mask):
            if not legal:
                continue
            result = game.preview_play([i], rolls="low")
            base = i * 12
            self.assertEqual(preview[base], 1.0)
            self.assertAlmostEqual(preview[base+1], math.log1p(result.total)/15, places=6)
            self.assertAlmostEqual(preview[base+2], math.log1p(result.chips)/10, places=6)
            self.assertAlmostEqual(preview[base+3], math.log1p(result.mult)/10, places=6)


if __name__ == "__main__":
    unittest.main()
