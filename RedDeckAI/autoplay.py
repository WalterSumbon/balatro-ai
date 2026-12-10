"""从第一底注开始，使用 BalatroBot 在本机托管一局红牌组。"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from jackdaw.bridge.backend import LiveBackend
from jackdaw.bridge.live import LiveAdapter
from jackdaw.env.action_space import (
    ActionType,
    FactoredAction,
    engine_action_to_factored,
    factored_to_engine_action,
    DEFAULT_MAX_FREE_MOVES,
)

BUNDLE = Path(__file__).resolve().parent.parent / "balatro_v4_mod_bundle"
sys.path.insert(0, str(BUNDLE))
from inference_example import BalatroV4Agent

ACTION_IDS = json.loads((BUNDLE / "id_mappings.json").read_text(encoding="utf-8"))[
    "action_types"
]
GROUPS = (
    ("hand_card", 15),
    ("joker", 15),
    ("consumable", 7),
    ("shop_item", 9),
    ("pack_card", 15),
)


def observe(game):
    """拆分训练参考编码器返回的动态实体区。"""
    data, counts, extra = game._g.red_deck_observation()
    data = np.asarray(data, dtype=np.float32)
    obs = {
        "global": data[:235],
        "extra_global": np.asarray(extra, dtype=np.float32),
        "entity_counts": np.asarray(counts),
    }
    pos = 235
    for (name, width), count in zip(GROUPS, counts, strict=True):
        end = pos + max(count, 1) * width
        obs[name] = data[pos:end].reshape(-1, width)
        pos = end
    return obs


def decide(agent, live, free_moves, carry):
    game = live.game
    obs = observe(game)
    widths = [len(obs[name]) for name, _ in GROUPS]
    h, j, c, s, _ = widths
    shop_start = h + j + c
    vouchers = shop_start + len(game.shop_jokers)
    starts = {
        8: shop_start,
        9: h,
        10: h + j,
        11: h + j,
        12: vouchers,
        13: vouchers + len(game.shop_vouchers),
        14: shop_start + s,
        15: h,
        16: h,
        17: 0,
        18: 0,
        22: shop_start,
    }
    entities = np.zeros((len(ActionType), sum(widths)), dtype=bool)
    types = np.zeros(len(ActionType), dtype=bool)
    for action in live.get_legal_actions():
        fa = engine_action_to_factored(action)
        kind = ACTION_IDS[fa.action_type.name]
        if (
            15 <= kind <= 20
            and free_moves >= DEFAULT_MAX_FREE_MOVES
            and (kind, fa.entity_target) != carry
        ):
            continue
        types[kind] = True
        if fa.entity_target is not None:
            entities[kind, starts[kind] + fa.entity_target] = True

    raw_types, raw_entities, raw_econ = game._g.red_deck_masks(widths)
    types &= np.frombuffer(bytes(raw_types), dtype=np.uint8).astype(bool)
    entities &= (
        np.frombuffer(bytes(raw_entities), dtype=np.uint8)
        .reshape(entities.shape)
        .astype(bool)
    )
    for kind in starts:
        types[kind] = entities[kind].any()
    econ = np.asarray(raw_econ, dtype=np.float32).reshape(-1, 4)

    def card_step(kind, slot, selected):
        cards, stop, preview = game._g.red_deck_pointer(kind, slot, widths, selected)
        return (
            np.frombuffer(bytes(cards), dtype=np.uint8).astype(bool),
            stop,
            np.asarray(preview, dtype=np.float32).reshape(h + 1, 12),
        )

    result = agent.decide(
        obs,
        types,
        entities,
        econ,
        stake=live.start_params["stake_level"],
        card_step_fn=card_step,
    )
    kind = result["action_type"]
    index = result["entity_slot"] - starts[kind] if result["has_entity"] else None
    action = FactoredAction(
        kind, tuple(sorted(result["selected_cards"])) or None, index
    )
    return action, factored_to_engine_action(action, game)


def play(live):
    """托管已接入的红牌组，记录每一步和终局。"""
    if live.start_params["back"] != "b_red":
        raise ValueError("请在红牌组的首个盲注选择界面启动托管")
    agent = BalatroV4Agent(BUNDLE)
    agent.reset_episode()
    free_moves = 0
    carry = None
    logging.info("开始 %s", live.start_params)
    while not (live.done or live.game.won):
        start = time.monotonic()
        factored, action = decide(agent, live, free_moves, carry)
        logging.info("步 %d %s %s", live.steps + 1, live.game.phase.value, action)
        live.step(action)
        kind, idx = factored.action_type, factored.entity_target
        if 15 <= kind <= 20:
            free_moves += int((kind, idx) != carry)
        else:
            free_moves = 0
        carry = None
        if kind in (15, 17) and idx > 0:
            carry = (kind, idx - 1)
        elif kind in (16, 18):
            carry = (kind, idx + 1)
        logging.info("动作完成 %.3f 秒", time.monotonic() - start)
    logging.info("结束 步数=%d 胜利=%s", live.steps, live.game.won)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=12346)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    live = LiveAdapter(LiveBackend(port=args.port))
    live.attach()
    play(live)


if __name__ == "__main__":
    main()
