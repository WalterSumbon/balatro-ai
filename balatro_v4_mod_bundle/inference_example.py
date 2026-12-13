"""Balatro RL v4 独立推理示例（零 jackdaw 依赖，仅需 PyTorch + NumPy）。

用法：
    python3 inference_example.py

本文件提供可直接集成到 Balatro Mod 本地推理服务中的 `BalatroV4Agent` 类，
并在 `__main__` 中演示一次完整的 3 阶段自回归前向推理（CPU 耗时仅数毫秒）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from balatro_v4_model import (
    BalatroV4PointerNet,
    CARD_ACTION_TYPES,
    D_CONSUMABLE,
    D_EXTRA_GLOBAL,
    D_GLOBAL,
    D_JOKER,
    D_PLAYING_CARD,
    D_POINTER_PREVIEW,
    D_SHOP,
    NUM_ACTION_TYPES,
)


class BalatroV4Agent:
    """封装 BalatroV4PointerNet 的单局有状态贪心推理器（维护 prev_ctx 跨步记忆）。"""

    def __init__(self, bundle_dir: str | Path, device: str = "cpu") -> None:
        self.bundle_dir = Path(bundle_dir)
        self.device = torch.device(device)
        cfg = json.loads((self.bundle_dir / "model_config.json").read_text(encoding="utf-8"))
        self.model = BalatroV4PointerNet(
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            d_ff=cfg["d_ff"],
            rope_base=cfg.get("rope_base", 100.0),
            num_value_bins=cfg.get("num_value_bins", 128),
            vmin=cfg.get("vmin", -2.0),
            vmax=cfg.get("vmax", 12.0),
            use_stake_features=cfg.get("use_stake_features", True),
        ).to(self.device)
        sd = torch.load(self.bundle_dir / "model_ema.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.prev_ctx = torch.zeros((1, self.model.d_model), dtype=torch.float32, device=self.device)

    def reset_episode(self) -> None:
        """新开一局游戏时重置跨步记忆。"""
        self.prev_ctx.zero_()

    @torch.inference_mode()
    def decide(
        self,
        obs: dict[str, np.ndarray],
        type_mask: np.ndarray,
        ent_mask: np.ndarray,
        ent_econ: np.ndarray,
        stake: int = 8,
        card_step_fn: Callable[[int, int, list[int]], tuple[np.ndarray, bool, np.ndarray]] | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
    ) -> dict[str, object]:
        """执行一次完整的 3 阶段自回归决策。

        Args:
            obs: 单步观测字典（不带 batch 维）：
                - global:        (235,) float32
                - extra_global:  (116,) float32
                - hand_card:     (H, 15) float32  (H >= 1，空手牌时可填全 0 且 entity_counts[0]=0)
                - joker:         (J, 19) float32  (J >= 1)
                - consumable:    (C, 7)  float32  (C >= 1)
                - shop_item:     (S, 9)  float32  (S >= 1)
                - pack_card:     (P, 15) float32  (P >= 1)
                - entity_counts: (5,)    int64    [n_hand, n_joker, n_cons, n_shop, n_pack]
            type_mask: (23,) bool，当前合法动作类型掩码。
            ent_mask:  (23, E) bool，E = H + J + C + S + P，各动作类型对应的合法实体槽位掩码。
            ent_econ:  (E, 4) float32，实体经济特征 [is_buy, log_cost, spendable, is_growth]。
            stake:     当前注数 1..8（1=白注，8=金注）。
            card_step_fn: 当选中需要选牌的动作（PlayHand=0 / Discard=1 / UseConsumable=11 / PickPackCard=14）时调用：
                输入 (act_type, act_ent, selected_card_indices)
                返回 (card_mask: (H,) bool, stop_valid: bool, card_previews: (H+1, 12) float32)。
                若为 None，则默认退化为“合法可选前 n_hand 张未选牌，preview 全 0”。
            greedy: True 使用 argmax 贪心推理（推荐用于 Mod）；False 按温度采样。

        Returns:
            {
                "action_type": int (0..22),
                "entity_slot": int (0..E-1, 若该动作无实体目标则为 0),
                "has_entity": bool,
                "selected_cards": list[int] (手牌槽位索引 0..H-1，最多 5 张),
                "win_probability": float (当前局面的预计通关率),
                "value": float (模型对该局面的预期回报估计),
            }
        """
        dev = self.device
        g_t = torch.from_numpy(np.asarray(obs["global"], dtype=np.float32))[None].to(dev)
        eg_t = torch.from_numpy(np.asarray(obs["extra_global"], dtype=np.float32))[None].to(dev)
        h_t = torch.from_numpy(np.asarray(obs["hand_card"], dtype=np.float32))[None].to(dev)
        j_t = torch.from_numpy(np.asarray(obs["joker"], dtype=np.float32))[None].to(dev)
        c_t = torch.from_numpy(np.asarray(obs["consumable"], dtype=np.float32))[None].to(dev)
        s_t = torch.from_numpy(np.asarray(obs["shop_item"], dtype=np.float32))[None].to(dev)
        p_t = torch.from_numpy(np.asarray(obs["pack_card"], dtype=np.float32))[None].to(dev)
        cnt_t = torch.from_numpy(np.asarray(obs["entity_counts"], dtype=np.int64))[None].to(dev)
        stake_t = torch.tensor([int(stake)], dtype=torch.int32, device=dev)
        tm_t = torch.from_numpy(np.asarray(type_mask, dtype=np.bool_))[None].to(dev)
        em_all_t = torch.from_numpy(np.asarray(ent_mask, dtype=np.bool_))[None].to(dev)
        econ_t = torch.from_numpy(np.asarray(ent_econ, dtype=np.float32))[None].to(dev)

        # Stage 1: 编码局面 + 选择动作类型 (0..22)
        ctx, ent_tokens, value, _ = self.model.encode_state(
            g_t, h_t, j_t, c_t, s_t, p_t, cnt_t,
            stake_ids=stake_t, extra_global=eg_t, prev_ctx=self.prev_ctx,
        )
        t_logits = self.model.score_type(ctx, tm_t)
        act_type = self._pick(t_logits, greedy, temperature)
        act_type_t = torch.tensor([act_type], dtype=torch.long, device=dev)

        # Stage 2: 选择实体槽位（若有）
        em_sel_t = em_all_t[:, act_type, :]  # (1, E)
        has_ent = bool(em_sel_t.any().item())
        if has_ent:
            e_logits = self.model.score_entity(ctx, ent_tokens, econ_t, act_type_t, em_sel_t)
            act_ent = self._pick(e_logits, greedy, temperature)
        else:
            act_ent = 0
        act_ent_t = torch.tensor([act_ent], dtype=torch.long, device=dev)
        has_ent_t = torch.tensor([has_ent], dtype=torch.bool, device=dev)

        # Stage 3: 若为选牌类动作，自回归逐张指牌（最多 5 张，遇到 STOP 终止）
        selected_cards: list[int] = []
        n_hand_pad = h_t.shape[1]
        n_hand_real = int(obs["entity_counts"][0])
        if act_type in CARD_ACTION_TYPES and n_hand_real > 0:
            hand_tokens = ent_tokens[:, :n_hand_pad, :]
            sel_state = self.model.init_card_state(ctx, ent_tokens, act_type_t, act_ent_t, has_ent_t)
            for _step in range(5):
                if card_step_fn is not None:
                    cm_np, stop_ok, prev_np = card_step_fn(act_type, act_ent, selected_cards)
                else:
                    cm_np = np.zeros(n_hand_pad, dtype=np.bool_)
                    for idx in range(n_hand_real):
                        if idx not in selected_cards:
                            cm_np[idx] = True
                    stop_ok = len(selected_cards) >= 1
                    prev_np = np.zeros((n_hand_pad + 1, D_POINTER_PREVIEW), dtype=np.float32)

                if not cm_np.any() and not stop_ok:
                    break
                cm_t = torch.from_numpy(np.asarray(cm_np, dtype=np.bool_))[None].to(dev)
                sv_t = torch.tensor([[bool(stop_ok)]], dtype=torch.bool, device=dev)
                valid_mask_t = torch.cat([cm_t, sv_t], dim=1)  # (1, H + 1)
                pv_t = torch.from_numpy(np.asarray(prev_np, dtype=np.float32))[None].to(dev)

                c_logits = self.model.score_card_step(sel_state, hand_tokens, pv_t, _step, valid_mask_t)
                pick = self._pick(c_logits, greedy, temperature)
                if pick == n_hand_pad:  # STOP token
                    break
                selected_cards.append(pick)
                pick_t = torch.tensor([pick], dtype=torch.long, device=dev)
                picked_mask_t = torch.tensor([True], dtype=torch.bool, device=dev)
                sel_state = self.model.update_card_state(sel_state, hand_tokens, pick_t, picked_mask_t)

        # 更新跨步记忆 prev_ctx
        self.prev_ctx.copy_(ctx)

        return {
            "action_type": act_type,
            "entity_slot": act_ent,
            "has_entity": has_ent,
            "selected_cards": selected_cards,
            "value": float(value[0].item()),
            "win_probability": self.model.predict_win_prob(ctx)[0].item(),
        }

    @staticmethod
    def _pick(logits: torch.Tensor, greedy: bool, temperature: float) -> int:
        if greedy:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())


if __name__ == "__main__":
    bundle_dir = Path(__file__).resolve().parent
    agent = BalatroV4Agent(bundle_dir, device="cpu")
    print("Loaded BalatroV4PointerNet successfully on CPU!")

    # 构造一个合法的战斗选牌局面（8 张手牌、5 张小丑、2 张消耗牌、4 个商店位、3 张卡包牌）
    H, J, C, S, P = 8, 5, 2, 4, 3
    E = H + J + C + S + P
    obs = {
        "global": np.zeros(D_GLOBAL, dtype=np.float32),
        "extra_global": np.zeros(D_EXTRA_GLOBAL, dtype=np.float32),
        "hand_card": np.zeros((H, D_PLAYING_CARD), dtype=np.float32),
        "joker": np.zeros((J, D_JOKER), dtype=np.float32),
        "consumable": np.zeros((C, D_CONSUMABLE), dtype=np.float32),
        "shop_item": np.zeros((S, D_SHOP), dtype=np.float32),
        "pack_card": np.zeros((P, D_PLAYING_CARD), dtype=np.float32),
        "entity_counts": np.array([H, J, C, S, P], dtype=np.int64),
    }
    obs["global"][1] = 1.0  # Phase::SelectingHand
    obs["global"][10] = 1.0 / 8.0  # Ante 1
    type_mask = np.zeros(NUM_ACTION_TYPES, dtype=np.bool_)
    type_mask[0] = True  # PlayHand
    type_mask[1] = True  # Discard
    ent_mask = np.zeros((NUM_ACTION_TYPES, E), dtype=np.bool_)
    ent_econ = np.zeros((E, 4), dtype=np.float32)

    # 预热 + 计 20 次平均延迟
    _ = agent.decide(obs, type_mask, ent_mask, ent_econ, stake=8)
    agent.reset_episode()
    t0 = time.perf_counter()
    res = None
    for _ in range(20):
        res = agent.decide(obs, type_mask, ent_mask, ent_econ, stake=8)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"Sample decision: {res} | Avg CPU latency: {dt_ms:.2f} ms/step")
