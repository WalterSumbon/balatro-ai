"""Balatro RL v4 独立纯 PyTorch 推理模型（零 jackdaw / 零外部训练依赖）。

直接加载 `model_ema.pt` 即可在 CPU 或 GPU 上运行完整的 3 阶段自回归决策推理。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# 观测与动作空间固定常量（与训练环境严格一致）
NUM_ACTION_TYPES = 23
NUM_CENTER_KEYS = 299
D_CONTENT = 34
D_GLOBAL = 235
D_EXTRA_GLOBAL = 116
D_PLAYING_CARD = 15
D_JOKER = 19
D_CONSUMABLE = 7
D_SHOP = 9
D_POINTER_PREVIEW = 12

# 需要实体目标的 ActionType（Buy/Sell/Use/Redeem/Open/Pick/Swap）
ENTITY_ACTION_TYPES = frozenset({8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22})
# 需要手牌指针解码的 ActionType（PlayHand=0, Discard=1, UseConsumable=11, PickPackCard=14）
CARD_ACTION_TYPES = frozenset({0, 1, 11, 14})


class RMSNorm(nn.Module):
    """基于 PyTorch 原生算子的 RMSNorm（兼容 PyTorch 2.4+，低版本自动回退）。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)


class HLGaussLoss(nn.Module):
    """128-bin 分类价值头支持模块（保留 centers/edges buffer 以严格匹配 checkpoint）。"""

    def __init__(self, vmin: float = -2.0, vmax: float = 12.0, num_bins: int = 128) -> None:
        super().__init__()
        self.vmin = vmin
        self.vmax = vmax
        self.num_bins = num_bins
        self.bin_width = (vmax - vmin) / num_bins
        self.sigma = 0.75 * self.bin_width
        edges = torch.linspace(vmin, vmax, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


class BalatroV3Block(nn.Module):
    """Pre-RMSNorm + QK-Norm + Grouped Partial RoPE + SwiGLU Transformer 块。"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rotary_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rotary_dim = rotary_dim

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_partial_rope(q, cos, sin, self.rotary_dim)
        k = _apply_partial_rope(k, cos, sin, self.rotary_dim)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.out_proj(attn_out)

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class BalatroV4PointerNet(nn.Module):
    """Balatro RL v4：全动态人类对齐主干 + 单步内部自回归选牌指针头。"""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 704,
        rope_base: float = 100.0,
        num_value_bins: int = 128,
        vmin: float = -2.0,
        vmax: float = 12.0,
        use_stake_features: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rotary_dim = self.head_dim // 2
        self.rope_base = rope_base
        self.use_stake_features = use_stake_features

        d_content = D_CONTENT
        self.register_buffer("content_table", torch.zeros((NUM_CENTER_KEYS + 1, d_content), dtype=torch.float32))

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        # 共享实体 ID Embedding + 静态内容表投影
        self.center_id_emb = nn.Embedding(NUM_CENTER_KEYS + 1, d_model, padding_idx=0)
        self.content_proj = nn.Linear(d_content, d_model)
        self.kind_emb = nn.Embedding(6, d_model)

        # 扑克牌离散属性 Embedding + 数值投影
        self.rank_emb = nn.Embedding(16, 32)
        self.suit_emb = nn.Embedding(5, 16)
        self.enh_emb = nn.Embedding(10, 16)
        self.ed_emb = nn.Embedding(6, 16)
        self.seal_emb = nn.Embedding(6, 16)
        self.card_proj = nn.Linear(D_PLAYING_CARD + 32 + 16 * 4, d_model)

        self.joker_num_proj = nn.Linear(D_JOKER, d_model)
        self.cons_num_proj = nn.Linear(D_CONSUMABLE, d_model)
        self.shop_num_proj = nn.Linear(D_SHOP, d_model)

        self.hand_pos_proj = nn.Linear(3, d_model)
        self.joker_pos_proj = nn.Linear(3, d_model)

        self.global_in_proj = nn.Sequential(
            nn.Linear(D_GLOBAL, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        if use_stake_features:
            self.stake_rule_proj: nn.Linear | None = nn.Linear(10, d_model)
            nn.init.zeros_(self.stake_rule_proj.weight)
            nn.init.zeros_(self.stake_rule_proj.bias)
        else:
            self.stake_rule_proj = None

        # 116 维人类明面额外全局特征
        self.boss_blind_emb = nn.Embedding(40, d_model, padding_idx=0)
        self.small_skip_tag_emb = nn.Embedding(32, d_model, padding_idx=0)
        self.big_skip_tag_emb = nn.Embedding(32, d_model, padding_idx=0)
        self.extra_num_proj = nn.Linear(D_EXTRA_GLOBAL - 5, d_model)

        # 零初始化跨步记忆注入
        self.prev_ctx_norm = RMSNorm(d_model)
        self.prev_ctx_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.prev_ctx_proj.weight)

        # N 层现代 Transformer 主干
        self.blocks = nn.ModuleList(
            [BalatroV3Block(d_model, n_heads, d_ff, self.rotary_dim) for _ in range(n_layers)]
        )
        self.encoder_norm = RMSNorm(d_model)

        self.decision_type_emb = nn.Embedding(2, d_model)
        self.global_ctx_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )

        # === 因子化单步自回归策略头 ===
        self.action_type_emb = nn.Embedding(NUM_ACTION_TYPES, d_model)
        # Stage 1: 动作类型头 (23 选 1)
        self.type_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, NUM_ACTION_TYPES),
        )
        # Stage 2: 实体指针头 (O(E))
        self.entity_q_proj = nn.Linear(d_model, d_model, bias=False)
        self.entity_k_proj = nn.Linear(d_model, d_model, bias=False)
        self.ent_econ_proj = nn.Linear(4, d_model)

        # Stage 3: 1..5 步自回归手牌指针解码器 (O(5H) + 增量得分预览)
        self.card_init_proj = nn.Linear(d_model, d_model)
        self.card_step_emb = nn.Embedding(5, d_model)
        self.card_q_proj = nn.Linear(d_model, d_model, bias=False)
        self.card_k_proj = nn.Linear(d_model, d_model, bias=False)
        self.card_preview_proj = nn.Sequential(
            nn.Linear(D_POINTER_PREVIEW, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.stop_token_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.card_add_proj = nn.Linear(d_model, d_model, bias=False)
        self.card_state_norm = RMSNorm(d_model)

        # 战斗 / 非战斗双标量 + 128-bin HL-Gauss 辅助价值头（与 v3 完全一致）
        self.hl_gauss = HLGaussLoss(vmin=vmin, vmax=vmax, num_bins=num_value_bins)
        self.combat_value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.non_combat_value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.combat_cat_value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, num_value_bins),
        )
        self.non_combat_cat_value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, num_value_bins),
        )
        self.win_prob_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for head in (
            self.type_head[-1],
            self.combat_value_head[-1],
            self.non_combat_value_head[-1],
            self.combat_cat_value_head[-1],
            self.non_combat_cat_value_head[-1],
        ):
            assert isinstance(head, nn.Linear)
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def _build_order_features(
        self, max_len: int, counts: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        bsz = counts.size(0)
        idx = torch.arange(max_len, device=counts.device, dtype=dtype).unsqueeze(0).expand(bsz, -1)
        cnt = counts.to(dtype).unsqueeze(1)
        valid = idx < cnt
        is_left = ((idx == 0) & valid).to(dtype)
        is_right = ((idx == (cnt - 1.0)) & valid).to(dtype)
        denom = (cnt - 1.0).clamp(min=1.0)
        rel_pos = torch.where(valid, idx / denom, torch.zeros_like(idx))
        return torch.stack([is_left, is_right, rel_pos], dim=-1)

    def _build_grouped_rope_cos_sin(
        self, n_hand: int, n_joker: int, n_cons: int, n_shop: int, n_pack: int,
        device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_len = 1 + n_hand + n_joker + n_cons + n_shop + n_pack
        half = self.rotary_dim // 2
        cos = torch.ones((1, 1, total_len, half), device=device, dtype=dtype)
        sin = torch.zeros((1, 1, total_len, half), device=device, dtype=dtype)
        inv_freq = self.rope_inv_freq
        if n_hand > 0:
            pos_h = torch.arange(n_hand, device=device, dtype=torch.float32)
            freqs_h = torch.outer(pos_h, inv_freq)
            cos[:, :, 1 : 1 + n_hand, :] = freqs_h.cos().to(dtype)
            sin[:, :, 1 : 1 + n_hand, :] = freqs_h.sin().to(dtype)
        if n_joker > 0:
            pos_j = torch.arange(n_joker, device=device, dtype=torch.float32)
            freqs_j = torch.outer(pos_j, inv_freq)
            j_start = 1 + n_hand
            cos[:, :, j_start : j_start + n_joker, :] = freqs_j.cos().to(dtype)
            sin[:, :, j_start : j_start + n_joker, :] = freqs_j.sin().to(dtype)
        return cos, sin

    def _encode_cards(self, cards: torch.Tensor, kind_id: int) -> torch.Tensor:
        rank_idx = torch.round(cards[..., 0] * 14.0).long().clamp(0, 15)
        suit_idx = torch.round(cards[..., 1] * 3.0).long().clamp(0, 4)
        enh_idx = torch.round(cards[..., 3] * 8.0).long().clamp(0, 9)
        ed_idx = torch.round(cards[..., 4] * 4.0).long().clamp(0, 5)
        seal_idx = torch.round(cards[..., 5] * 4.0).long().clamp(0, 5)
        feat = torch.cat(
            [
                cards,
                self.rank_emb(rank_idx),
                self.suit_emb(suit_idx),
                self.enh_emb(enh_idx),
                self.ed_emb(ed_idx),
                self.seal_emb(seal_idx),
            ],
            dim=-1,
        )
        return self.card_proj(feat) + self.kind_emb.weight[kind_id]

    def _encode_center_entities(
        self, feats: torch.Tensor, num_proj: nn.Linear, kind_id: int
    ) -> torch.Tensor:
        cid = torch.round(feats[..., 0] * NUM_CENTER_KEYS).long().clamp(0, NUM_CENTER_KEYS)
        return (
            self.center_id_emb(cid)
            + self.content_proj(self.content_table[cid])
            + num_proj(feats)
            + self.kind_emb.weight[kind_id]
        )

    def encode_state(
        self,
        global_feat: torch.Tensor,
        hand_card: torch.Tensor,
        joker: torch.Tensor,
        consumable: torch.Tensor,
        shop_item: torch.Tensor,
        pack_card: torch.Tensor,
        entity_counts: torch.Tensor,
        stake_ids: torch.Tensor | None = None,
        extra_global: torch.Tensor | None = None,
        prev_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """运行一次 Transformer 主干编码，返回 (ctx, ent_tokens, value, cat_logits)。"""
        bsz = global_feat.size(0)
        device = global_feat.device
        dtype = global_feat.dtype
        n_hand = hand_card.size(1)
        n_joker = joker.size(1)
        n_cons = consumable.size(1)
        n_shop = shop_item.size(1)
        n_pack = pack_card.size(1)

        if self.stake_rule_proj is not None:
            if stake_ids is not None:
                st = stake_ids.to(device=device, dtype=dtype)
                j_idx = torch.arange(n_joker, device=device).unsqueeze(0)
                j_valid = (j_idx < entity_counts[:, 1].unsqueeze(1)).to(dtype)
                n_rental = ((joker[..., 7] > 0.5).to(dtype) * j_valid).sum(dim=1)
                stake_feat = torch.stack(
                    [
                        st / 8.0,
                        (st >= 2.0).to(dtype),
                        (st >= 3.0).to(dtype),
                        (st >= 4.0).to(dtype),
                        (st >= 5.0).to(dtype),
                        (st >= 6.0).to(dtype),
                        (st >= 7.0).to(dtype),
                        (st >= 8.0).to(dtype),
                        n_rental / 5.0,
                        (n_rental * 3.0) / 15.0,
                    ],
                    dim=-1,
                )
                stake_vec: torch.Tensor | float = self.stake_rule_proj(stake_feat)
            else:
                stake_vec = 0.0 * self.stake_rule_proj.bias.unsqueeze(0).expand(bsz, -1)
        else:
            stake_vec = 0.0

        if extra_global is not None:
            back_cid = torch.round(extra_global[:, 0]).long().clamp(0, NUM_CENTER_KEYS)
            boss_id = torch.round(extra_global[:, 1]).long().clamp(0, 39)
            sm_tag_id = torch.round(extra_global[:, 2]).long().clamp(0, 31)
            bg_tag_id = torch.round(extra_global[:, 3]).long().clamp(0, 31)
            fool_cid = torch.round(extra_global[:, 48]).long().clamp(0, NUM_CENTER_KEYS)
            fool_mask = (fool_cid > 0).unsqueeze(-1).to(dtype)
            extra_num = torch.cat([extra_global[:, 4:48], extra_global[:, 49:]], dim=-1).to(dtype)
            extra_vec: torch.Tensor | float = (
                self.center_id_emb(back_cid)
                + self.content_proj(self.content_table[back_cid])
                + (self.center_id_emb(fool_cid) + self.content_proj(self.content_table[fool_cid])) * fool_mask
                + self.boss_blind_emb(boss_id)
                + self.small_skip_tag_emb(sm_tag_id)
                + self.big_skip_tag_emb(bg_tag_id)
                + self.extra_num_proj(extra_num)
            )
        else:
            extra_vec = 0.0

        mem_vec: torch.Tensor | float = (
            self.prev_ctx_proj(self.prev_ctx_norm(prev_ctx.to(dtype)))
            if prev_ctx is not None
            else 0.0
        )

        g_tok = (
            self.global_in_proj(global_feat) + self.kind_emb.weight[0] + stake_vec + extra_vec + mem_vec
        ).unsqueeze(1)
        h_pos = self._build_order_features(n_hand, entity_counts[:, 0], dtype)
        j_pos = self._build_order_features(n_joker, entity_counts[:, 1], dtype)
        h_tok = self._encode_cards(hand_card, 1) + self.hand_pos_proj(h_pos)
        j_tok = self._encode_center_entities(joker, self.joker_num_proj, 2) + self.joker_pos_proj(j_pos)
        c_tok = self._encode_center_entities(consumable, self.cons_num_proj, 3)
        s_tok = self._encode_center_entities(shop_item, self.shop_num_proj, 4)

        p_is_non_playing = (pack_card[..., 14] > 0.5).unsqueeze(-1).to(dtype)
        p_cid = torch.round(pack_card[..., 0] * NUM_CENTER_KEYS).long().clamp(0, NUM_CENTER_KEYS)
        p_center_vec = (
            self.center_id_emb(p_cid) + self.content_proj(self.content_table[p_cid])
        ) * p_is_non_playing
        p_tok = self._encode_cards(pack_card, 5) + p_center_vec

        tokens = torch.cat([g_tok, h_tok, j_tok, c_tok, s_tok, p_tok], dim=1)

        def _valid_mask(counts: torch.Tensor, max_len: int) -> torch.Tensor:
            idx = torch.arange(max_len, device=device).unsqueeze(0)
            return idx < counts.unsqueeze(1)

        valid_mask = torch.cat(
            [
                torch.ones((bsz, 1), dtype=torch.bool, device=device),
                _valid_mask(entity_counts[:, 0], n_hand),
                _valid_mask(entity_counts[:, 1], n_joker),
                _valid_mask(entity_counts[:, 2], n_cons),
                _valid_mask(entity_counts[:, 3], n_shop),
                _valid_mask(entity_counts[:, 4], n_pack),
            ],
            dim=1,
        )
        attn_mask = valid_mask[:, None, None, :]

        cos, sin = self._build_grouped_rope_cos_sin(
            n_hand, n_joker, n_cons, n_shop, n_pack, device, tokens.dtype
        )
        enc_out = tokens
        for blk in self.blocks:
            enc_out = blk(enc_out, cos, sin, attn_mask)
        enc_out = self.encoder_norm(enc_out)

        g_out = enc_out[:, 0, :]
        ent_tokens = enc_out[:, 1:, :]  # (B, E, d_model)
        valid_f = valid_mask.unsqueeze(-1).to(enc_out.dtype)
        pooled = (enc_out * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

        is_combat = global_feat[:, 1] > 0.5
        dt_emb = self.decision_type_emb(is_combat.long())
        ctx = self.global_ctx_proj(torch.cat([g_out, pooled], dim=-1)) + dt_emb + stake_vec + extra_vec

        v_c = self.combat_value_head(ctx).squeeze(-1)
        v_nc = self.non_combat_value_head(ctx).squeeze(-1)
        value = torch.where(is_combat, v_c, v_nc)
        cat_c = self.combat_cat_value_head(ctx)
        cat_nc = self.non_combat_cat_value_head(ctx)
        cat_logits = torch.where(is_combat.unsqueeze(-1), cat_c, cat_nc)
        return ctx, ent_tokens, value.float(), cat_logits.float()

    def predict_win_prob(self, ctx: torch.Tensor) -> torch.Tensor:
        """预测当前局面最终通关的概率。"""
        return torch.sigmoid(self.win_prob_head(ctx).squeeze(-1).float())

    def score_type(self, ctx: torch.Tensor, type_mask: torch.Tensor) -> torch.Tensor:
        """Stage 1: 动作类型打分 (B, 23)。"""
        logits = self.type_head(ctx).float()
        return logits.masked_fill(~type_mask, -1e9)

    def score_entity(
        self,
        ctx: torch.Tensor,
        ent_tokens: torch.Tensor,
        ent_econ: torch.Tensor,
        action_type: torch.Tensor,
        ent_mask_for_type: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 2: 实体指针打分 (B, E)。"""
        q = self.entity_q_proj(ctx + self.action_type_emb(action_type))  # (B, D)
        k = self.entity_k_proj(ent_tokens) + self.ent_econ_proj(ent_econ.to(ent_tokens.dtype))
        logits = (q.unsqueeze(1) * k).sum(dim=-1).float() * (self.d_model ** -0.5)
        return logits.masked_fill(~ent_mask_for_type, -1e9)

    def init_card_state(
        self,
        ctx: torch.Tensor,
        ent_tokens: torch.Tensor,
        action_type: torch.Tensor,
        ent_slot: torch.Tensor,
        has_ent: torch.Tensor,
    ) -> torch.Tensor:
        """初始化 1..5 步手牌指针解码器隐藏状态 (B, D)。"""
        bsz = ctx.size(0)
        e_len = ent_tokens.size(1)
        safe_slot = ent_slot.clamp(0, max(0, e_len - 1))
        ent_vec = ent_tokens[torch.arange(bsz, device=ctx.device), safe_slot]
        ent_vec = ent_vec * has_ent.unsqueeze(-1).to(ent_vec.dtype)
        return self.card_init_proj(ctx + self.action_type_emb(action_type) + ent_vec)

    def score_card_step(
        self,
        sel_state: torch.Tensor,
        hand_tokens: torch.Tensor,
        preview_feats: torch.Tensor,
        step_idx: int,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 3 单步手牌指针打分 (B, H + 1)，最后一维为 <STOP>。"""
        bsz, n_hand, _ = hand_tokens.shape
        q = self.card_q_proj(sel_state + self.card_step_emb.weight[step_idx])  # (B, D)
        prev_emb = self.card_preview_proj(preview_feats.to(hand_tokens.dtype))  # (B, H+1, D)
        k_cards = self.card_k_proj(hand_tokens) + prev_emb[:, :n_hand, :]
        k_stop = self.stop_token_emb.to(hand_tokens.dtype).view(1, 1, -1).expand(bsz, 1, -1) + prev_emb[:, n_hand : n_hand + 1, :]
        k = torch.cat([k_cards, k_stop], dim=1)  # (B, H+1, D)
        logits = (q.unsqueeze(1) * k).sum(dim=-1).float() * (self.d_model ** -0.5)
        return logits.masked_fill(~valid_mask, -1e9)

    def update_card_state(
        self,
        sel_state: torch.Tensor,
        hand_tokens: torch.Tensor,
        pick_idx: torch.Tensor,
        picked_card_mask: torch.Tensor,
    ) -> torch.Tensor:
        """选中一张手牌后，以置换友好的残差方式更新指针状态。"""
        bsz, n_hand, _ = hand_tokens.shape
        safe_idx = pick_idx.clamp(0, max(0, n_hand - 1))
        picked_vec = hand_tokens[torch.arange(bsz, device=sel_state.device), safe_idx]
        updated = self.card_state_norm(sel_state + self.card_add_proj(picked_vec))
        return torch.where(picked_card_mask.unsqueeze(-1), updated, sel_state)

    def evaluate_actions(
        self,
        global_feat: torch.Tensor,
        hand_card: torch.Tensor,
        joker: torch.Tensor,
        consumable: torch.Tensor,
        shop_item: torch.Tensor,
        pack_card: torch.Tensor,
        entity_counts: torch.Tensor,
        type_mask: torch.Tensor,          # (B, 23) bool
        ent_mask_for_type: torch.Tensor,  # (B, E) bool（已按 act_type 切片）
        ent_econ: torch.Tensor,           # (B, E, 4) float
        act_type: torch.Tensor,           # (B,) int64
        act_ent: torch.Tensor,            # (B,) int64
        act_has_ent: torch.Tensor,        # (B,) bool
        act_card_picks: torch.Tensor,     # (B, 5) int64，值域 0..H（H=<STOP>）
        act_card_active: torch.Tensor,    # (B, 5) bool
        act_card_masks: torch.Tensor,     # (B, 5, H+1) bool
        act_card_previews: torch.Tensor,  # (B, 5, H+1, 12) float
        stake_ids: torch.Tensor | None = None,
        extra_global: torch.Tensor | None = None,
        prev_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPO Opt 阶段纯 GPU 并行 Teacher-Forcing 评估，返回 (joint_logp, joint_entropy, value, cat_logits)。"""
        ctx, ent_tokens, value, cat_logits = self.encode_state(
            global_feat, hand_card, joker, consumable, shop_item, pack_card,
            entity_counts, stake_ids=stake_ids, extra_global=extra_global, prev_ctx=prev_ctx,
        )
        n_hand = hand_card.size(1)
        hand_tokens = ent_tokens[:, :n_hand, :]

        # 1. Action type logp & entropy
        t_logits = self.score_type(ctx, type_mask)
        t_dist = torch.distributions.Categorical(logits=t_logits)
        joint_logp = t_dist.log_prob(act_type)
        joint_ent = t_dist.entropy()

        # 2. Entity pointer logp & entropy（仅对需要实体的样本计入；防全 False 掩码 NaN）
        safe_ent_mask = ent_mask_for_type.clone()
        safe_ent_mask[~act_has_ent, 0] = True
        e_logits = self.score_entity(ctx, ent_tokens, ent_econ, act_type, safe_ent_mask)
        e_dist = torch.distributions.Categorical(logits=e_logits)
        has_ent_f = act_has_ent.float()
        joint_logp = joint_logp + e_dist.log_prob(act_ent.clamp(0, ent_tokens.size(1) - 1)) * has_ent_f
        joint_ent = joint_ent + e_dist.entropy() * has_ent_f

        # 3. 5 步自回归手牌指针 Teacher-Forcing
        sel_state = self.init_card_state(ctx, ent_tokens, act_type, act_ent, act_has_ent)
        for m in range(5):
            active_m = act_card_active[:, m]
            safe_cm = act_card_masks[:, m, :].clone()
            safe_cm[~active_m, n_hand] = True  # 非活跃样本用 <STOP> 占位防止全 -1e9 NaN
            c_logits = self.score_card_step(
                sel_state, hand_tokens, act_card_previews[:, m, :, :], m, safe_cm
            )
            c_dist = torch.distributions.Categorical(logits=c_logits)
            pick_m = act_card_picks[:, m].clamp(0, n_hand)
            active_f = active_m.float()
            joint_logp = joint_logp + c_dist.log_prob(pick_m) * active_f
            joint_ent = joint_ent + c_dist.entropy() * active_f
            picked_card = active_m & (pick_m < n_hand)
            if m < 4:
                sel_state = self.update_card_state(sel_state, hand_tokens, pick_m, picked_card)

        return joint_logp, joint_ent, value, cat_logits

    def forward(self, *args, **kwargs):
        """DDP 兼容转发入口，默认调用 evaluate_actions。"""
        return self.evaluate_actions(*args, **kwargs)

    def split_muon_adam_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        muon_list = self.muon_parameters()
        muon_ids = {id(p) for p in muon_list}
        adam_list = [p for p in self.parameters() if p.requires_grad and id(p) not in muon_ids]
        return muon_list, adam_list

    def count_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        muon_params = sum(p.numel() for p in self.muon_parameters())
        return total, muon_params

    def muon_parameters(self) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        skip_names = (
            "emb", "norm", "bias", "stake_rule_proj",
            "type_head.2", "combat_value_head.2", "non_combat_value_head.2",
            "combat_cat_value_head.2", "non_combat_cat_value_head.2",
        )
        for name, p in self.named_parameters():
            if not p.requires_grad or p.ndim != 2:
                continue
            if any(k in name for k in skip_names):
                continue
            out.append(p)
        return out


def _sample_categorical(logits: torch.Tensor, greedy: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """零校验快速分类采样，数学上与 Categorical(logits=logits) 完全等价。"""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if greedy:
        action = log_probs.argmax(dim=-1)
    else:
        action = torch.multinomial(log_probs.exp(), 1).squeeze(-1)
    logp = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    return action, logp

