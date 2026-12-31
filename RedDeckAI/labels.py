"""Bilingual descriptions for the in-game AI panel."""

def describe(method, params, language="zh"):
    """Format the same action for either panel language without re-running inference."""
    if language == "zh":
        names = {"select": "选择盲注", "skip": "跳过盲注", "play": "出牌", "discard": "弃牌",
                 "cash_out": "收取奖励", "next_round": "离开商店", "reroll": "刷新商店",
                 "buy": "购买", "sell": "出售", "use": "使用", "pack": "选取卡包内容", "rearrange": "调整顺序"}
        areas = {"cards": "手牌", "card": "牌", "voucher": "优惠券", "pack": "补充包",
                 "joker": "小丑牌", "consumable": "消耗牌", "targets": "目标手牌",
                 "hand": "手牌", "jokers": "小丑牌", "consumables": "消耗牌"}
        skip_pack, separator = "跳过卡包", "、"
    else:
        names = {"select": "Select blind", "skip": "Skip blind", "play": "Play", "discard": "Discard",
                 "cash_out": "Cash out", "next_round": "Leave shop", "reroll": "Reroll shop",
                 "buy": "Buy", "sell": "Sell", "use": "Use", "pack": "Pick pack card", "rearrange": "Rearrange"}
        areas = {"cards": "Hand", "card": "Card", "voucher": "Voucher", "pack": "Booster",
                 "joker": "Joker", "consumable": "Consumable", "targets": "Target hand",
                 "hand": "Hand", "jokers": "Jokers", "consumables": "Consumables"}
        skip_pack, separator = "Skip pack", ", "
    if method == "pack" and params.get("skip"):
        return skip_pack
    details = []
    for key, val in params.items():
        if isinstance(val, bool):
            continue
        items = val if isinstance(val, list) else [val]
        details.append(areas.get(key, key) + " " + separator.join(str(i+1) for i in items))
    return " · ".join([names[method], *details])
