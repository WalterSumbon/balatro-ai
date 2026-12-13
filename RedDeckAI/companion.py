"""游戏内 AI 面板的本地推理服务。"""

import argparse
import logging
import time

import httpx
from jackdaw.core import Game

from autoplay import BUNDLE, BalatroV4Agent, LiveAdapter, LiveBackend, decide, torch


def load_position(snapshot):
    """恢复 Lua JSON 无法区分的空字典，再导入当前游戏局面。"""
    for section, names in {
        "sets": ("pool_flags", "bosses_used"),
        "game": ("orbital_choices",),
        "consumeable_usage": ("by_key", "totals"),
        "rng": ("streams",),
        "current_round": ("ancient_card", "idol_card", "castle_card", "mail_card"),
    }.items():
        for name in names:
            if snapshot[section].get(name) == []:
                snapshot[section][name] = {}
    if snapshot["modifiers"] == []:
        snapshot["modifiers"] = {}
    # The Mouth 的首手尚未确定时，Balatro 用 false 表示空牌型。
    if snapshot["blind"].get("mouth_hand") is False:
        del snapshot["blind"]["mouth_hand"]
    # 读档会恢复旧牌的 sort_id，游戏发号器却从本次进程的计数继续。
    # 先保留手牌编号供卡包 dealt 引用，其他冲突只在引擎快照内重新编号。
    areas = snapshot["areas"]
    seen = set()
    sim = snapshot["sim"]
    for area in ("hand", "deck", "discard", "play", "jokers", "consumables",
                 "shop_jokers", "shop_vouchers", "shop_booster", "pack_cards"):
        for card in areas[area]:
            if card["sort_id"] in seen:
                card["sort_id"] = sim["next_sort_id"]
                sim["next_sort_id"] += 1
            seen.add(card["sort_id"])
    return Game.from_dict(snapshot)


class Position(LiveAdapter):
    """复用实机合法动作过滤，只对当前快照推理。"""

    def __init__(self, game, stake):
        super().__init__(None)
        self._shadow = game
        self._shadow_view = game.bot_view()
        self._start = {"stake_level": stake}


def describe(method, params):
    names = {"select":"选择盲注", "skip":"跳过盲注", "play":"出牌", "discard":"弃牌",
             "cash_out":"收取奖励", "next_round":"离开商店", "reroll":"刷新商店",
             "buy":"购买", "sell":"出售", "use":"使用", "pack":"选取卡包内容", "rearrange":"调整顺序"}
    areas = {"cards":"手牌", "card":"牌", "voucher":"优惠券", "pack":"补充包",
             "joker":"小丑牌", "consumable":"消耗牌", "targets":"目标手牌",
             "hand":"手牌", "jokers":"小丑牌", "consumables":"消耗牌"}
    if method == "pack" and params.get("skip"):
        return "跳过卡包"
    details = []
    for key, val in params.items():
        if isinstance(val, bool):
            continue
        items = val if isinstance(val, list) else [val]
        details.append(areas.get(key,key) + " " + "、".join(str(i+1) for i in items))
    return " · ".join([names[method], *details])


def next_move(agent, game, stake, memory):
    factored, action, probability = decide(agent, Position(game,stake), *memory)
    kind, idx = factored.action_type, factored.entity_target
    count, carry = memory
    count = count + int((kind,idx) != carry) if 15 <= kind <= 20 else 0
    carry = None
    if kind in (15,17) and idx > 0:
        carry = (kind,idx-1)
    elif kind in (16,18):
        carry = (kind,idx+1)
    return action, (count,carry), probability


def serve(port):
    torch.set_num_threads(1)
    rpc = LiveBackend(port=port)
    agent = BalatroV4Agent(BUNDLE)
    revision, run = -1, None
    memory = (0, None)
    while True:
        state = rpc.handle("red_ai_status", {"revision": revision})
        if state["revision"] == revision:
            time.sleep(.15)
            continue
        revision = state["revision"]
        if state["run"] != run or state["mode"] == 1:
            run = state["run"]
            agent.reset_episode()
            memory = (0, None)
        snapshot = state.get("snapshot")
        if not snapshot:
            continue
        try:
            game = load_position(snapshot)
            action, memory, probability = next_move(agent, game, snapshot["run"]["stake"], memory)
            method, args = game.bot_request(action)
            label = f"{describe(method, args)}\n预计通关率  {probability:.1%}"
            rpc.handle("red_ai_info", dict(revision=revision, action=label))
            if state["mode"] == 3:
                time.sleep(.8)
                rpc.handle("red_ai_act", dict(revision=revision, method=method, args=args))
        except (httpx.ConnectError, httpx.ReadError):
            raise
        except Exception as error:
            logging.exception("局面推理或动作执行失败")
            rpc.handle("red_ai_info", dict(revision=revision, action="AI 暂停："+str(error)[:100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=12346)
    try:
        serve(parser.parse_args().port)
    except httpx.ConnectError:
        logging.info("游戏连接已关闭")
