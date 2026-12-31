//! 单局桥接，计算公式来自训练补充包 vector.rs。
use crate::{
    action::{ActionType, Targets, consumable_target_info},
    gym::{entity_source, entity_takes},
    mask::ActionMask,
};
use jackdaw_core::{action::Action, area::AreaId, game::Game, rng::RollBound, state::Phase};
const D_POINTER_PREVIEW: usize = 12;

pub fn encode(
    game: &Game,
    mask: &ActionMask,
    max_counts: [usize; 5],
    tm: &mut [u8],
    em: &mut [u8],
    econ: &mut [f32],
) {
    let e_tot = max_counts.iter().sum::<usize>();
    let off_joker = max_counts[0];
    let off_cons = off_joker + max_counts[1];
    let off_shop = off_cons + max_counts[2];
    let gs = &game.gs;
    let areas = &gs.areas;
    let n_shop_jokers = areas.get(AreaId::ShopJokers).len();
    let n_shop_vouchers = areas.get(AreaId::ShopVouchers).len();

    // Per-entity economy features: [log_cost/5, log_sell/5, spendable_ratio, affordable]
    let dollars = gs.dollars;
    let interest = crate::observation::interest_units(gs, dollars);
    let spendable = (dollars - interest * 5.0).max(0.0);

    for (i, c) in areas.jokers().iter().take(max_counts[1]).enumerate() {
        if c.facing == jackdaw_core::card::Facing::Back {
            continue;
        }
        let b = (off_joker + i) * 4;
        econ[b + 1] = ((1.0 + c.sell_cost.max(0.0)).ln() / 5.0) as f32;
    }
    for (i, c) in areas.consumables().iter().take(max_counts[2]).enumerate() {
        let b = (off_cons + i) * 4;
        econ[b + 1] = ((1.0 + c.sell_cost.max(0.0)).ln() / 5.0) as f32;
    }
    let shop_items = areas
        .shop_jokers()
        .iter()
        .chain(areas.shop_vouchers().iter())
        .chain(areas.shop_booster().iter());
    for (i, c) in shop_items.take(max_counts[3]).enumerate() {
        let b = (off_shop + i) * 4;
        let cost = c.cost.max(0.0);
        econ[b] = ((1.0 + cost).ln() / 5.0) as f32;
        econ[b + 2] = ((spendable - cost).clamp(-25.0, 25.0) / 25.0) as f32;
        econ[b + 3] = if cost <= 0.0 || cost <= dollars - gs.bankrupt_at {
            1.0
        } else {
            0.0
        };
    }

    let legal_card_count = mask.card_mask.iter().filter(|&&b| b).count();
    for (ti, &allowed) in mask.type_mask.iter().enumerate() {
        if !allowed {
            continue;
        }
        let Some(t) = ActionType::from_index(ti) else {
            continue;
        };
        match t.targets() {
            Targets::None => {
                tm[ti] = 1;
            }
            Targets::Cards => {
                let lo = mask.min_card_select.min(legal_card_count);
                if legal_card_count > 0 && lo <= mask.max_card_select {
                    tm[ti] = 1;
                }
            }
            Targets::Entity | Targets::EntityCards => {
                let mut any_ent = false;
                if let Some(sub_em) = mask.entity_mask(t) {
                    for (ei, &ok) in sub_em.iter().enumerate() {
                        if !ok {
                            continue;
                        }
                        if t.targets() == Targets::EntityCards {
                            let Some(card) = entity_source(game, t).get(ei) else {
                                continue;
                            };
                            let (lo, _hi, needs) = consumable_target_info(card);
                            if needs {
                                let valid_n = mask
                                    .card_mask
                                    .iter()
                                    .enumerate()
                                    .filter(|&(j, &b)| b && entity_takes(game, t, ei, j))
                                    .count();
                                let forced_ok = mask.forced_card.is_none_or(|f| {
                                    mask.card_mask.get(f).copied().unwrap_or(false)
                                        && entity_takes(game, t, ei, f)
                                });
                                if valid_n < lo || !forced_ok {
                                    continue;
                                }
                            }
                        }
                        if let Some(slot) =
                            local_to_global_slot(t, ei, max_counts, n_shop_jokers, n_shop_vouchers)
                        {
                            em[ti * e_tot + slot] = 1;
                            any_ent = true;
                        }
                    }
                }
                if any_ent {
                    tm[ti] = 1;
                }
            }
        }
    }
}

pub fn pointer(
    game: &Game,
    mask: &ActionMask,
    at_i: usize,
    eslot: usize,
    max_counts: [usize; 5],
    sc: &[i32],
    cm: &mut [u8],
    sv: &mut u8,
    prev: &mut [f32],
) {
    let max_h = max_counts[0];
    let slen = sc.len();
    let Some(t) = ActionType::from_index(at_i as usize) else {
        return;
    };
    let areas = &game.gs.areas;
    let n_shop_jokers = areas.get(AreaId::ShopJokers).len();
    let n_shop_vouchers = areas.get(AreaId::ShopVouchers).len();

    let (lo, hi, local_ent) = match t.targets() {
        Targets::Cards => (mask.min_card_select, mask.max_card_select, None),
        Targets::EntityCards => {
            let ei = global_to_local_entity(t, eslot, max_counts, n_shop_jokers, n_shop_vouchers);
            let Some(card) = entity_source(game, t).get(ei) else {
                return;
            };
            let (lo, hi, needs) = consumable_target_info(card);
            if !needs {
                return;
            }
            (lo, hi, Some(ei))
        }
        _ => return,
    };

    let k = (slen).min(5);
    let mut selected: Vec<usize> = Vec::with_capacity(k + 1);
    for &c in sc.iter().take(k) {
        if c >= 0 {
            selected.push(c as usize);
        }
    }
    let forced = mask.forced_card;
    let has_forced = forced.is_none_or(|f| selected.contains(&f));
    let hi_eff = hi.min(5).min(max_h);
    let lo_eff = lo.min(hi_eff);

    if selected.len() >= lo_eff && has_forced {
        *sv = 1;
    }

    if selected.len() < hi_eff {
        let must_pick_forced = !has_forced && selected.len() + 1 == hi_eff;
        for j in 0..max_h.min(mask.card_mask.len()) {
            if !mask.card_mask[j] || selected.contains(&j) {
                continue;
            }
            if must_pick_forced && forced != Some(j) {
                continue;
            }
            if let Some(ei) = local_ent
                && !entity_takes(game, t, ei, j)
            {
                continue;
            }
            cm[j] = 1;
        }
    }

    // 1. Potential hand-type structural guidance (4d at offset [8..12], zero-sim bit/count math)
    if t == ActionType::PlayHand || t == ActionType::Discard {
        let hand_cards = game.gs.areas.hand();
        let n_hand_real = hand_cards.len().min(max_h);
        let mut card_rank = [255u8; 64];
        let mut card_suit = [255u8; 64];
        let mut card_wild = [false; 64];
        let cap_n = n_hand_real.min(64);
        for (ci, c) in hand_cards.iter().take(cap_n).enumerate() {
            if c.facing != jackdaw_core::card::Facing::Back && !c.is_stone() {
                if let Some(b) = c.base {
                    let ri = usize::from(b.value.id()).saturating_sub(2);
                    if ri < 13 {
                        card_rank[ci] = ri as u8;
                    }
                    let si = match b.suit {
                        jackdaw_core::card::Suit::Spades => 0,
                        jackdaw_core::card::Suit::Hearts => 1,
                        jackdaw_core::card::Suit::Clubs => 2,
                        jackdaw_core::card::Suit::Diamonds => 3,
                    };
                    card_suit[ci] = si;
                    card_wild[ci] = c.center == jackdaw_data::centers::M_WILD;
                }
            }
        }

        // Helper: compute [max_pot_hand/11, keeps_flush, keeps_straight, max_kind/4]
        let write_pot = |sel: &[usize], rem_budget: usize, out_slot: &mut [f32]| {
            let (pot_rank, can_fl, can_st, max_k) = compute_hand_potential(
                sel,
                cap_n,
                rem_budget,
                &card_rank[..cap_n],
                &card_suit[..cap_n],
                &card_wild[..cap_n],
            );
            out_slot[8] = (pot_rank as f32) / 11.0;
            out_slot[9] = if can_fl { 1.0 } else { 0.0 };
            out_slot[10] = if can_st { 1.0 } else { 0.0 };
            out_slot[11] = (max_k.saturating_sub(1) as f32 / 4.0).min(1.0);
        };

        if *sv == 1 && !selected.is_empty() {
            let stop_base = max_h * D_POINTER_PREVIEW;
            write_pot(
                &selected,
                0,
                &mut prev[stop_base..stop_base + D_POINTER_PREVIEW],
            );
        }
        let rem_after_pick = hi_eff.saturating_sub(selected.len() + 1);
        for j in 0..max_h {
            if cm[j] == 1 {
                selected.push(j);
                let base = j * D_POINTER_PREVIEW;
                write_pot(
                    &selected,
                    rem_after_pick,
                    &mut prev[base..base + D_POINTER_PREVIEW],
                );
                selected.pop();
            }
        }
    }

    // 2. Incremental score preview from public information (8d at offset [0..8]).
    if t == ActionType::PlayHand && game.gs.phase == Phase::SelectingHand {
        // A live snapshot contains the true hidden cards and RNG. Rebuild once from
        // the player's view, without a real-game shadow or seed. Normalize opaque
        // card ids so they cannot influence the sampling. All candidates and STOP
        // share the same deterministic hypothetical world.
        let view = jackdaw_core::rebuild::without_ids(&game.player_view(0));
        let Ok(rebuilt) = Game::from_player_view(&view, None, Some("BALATRO_PREVIEW_K0")) else {
            // Fail closed: keep legality and structural guidance, leave score slots zero.
            return;
        };
        let preview_game = rebuilt.game;
        let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
        let rem_chips = (blind_chips - game.gs.chips).max(1.0);
        let mut base_log_total = 0.0f64;

        let eval_play = |cards: &[usize], out_slot: &mut [f32], base_log: f64| -> f64 {
            let mut sorted = cards.to_vec();
            sorted.sort_unstable();
            let mut trial = preview_game.clone();
            trial.set_roll_bound(Some(RollBound::Low));
            if trial.step(&Action::PlayHand(sorted)).is_ok()
                && let Some(sc_res) = trial.gs.sim.last_score
            {
                let total = if sc_res.total.is_finite() {
                    sc_res.total.max(0.0)
                } else {
                    0.0
                };
                let chips = if sc_res.chips.is_finite() {
                    sc_res.chips.max(0.0)
                } else {
                    0.0
                };
                let mult = if sc_res.mult.is_finite() {
                    sc_res.mult.max(0.0)
                } else {
                    0.0
                };
                let log_tot = (1.0 + total).ln();
                out_slot[0] = 1.0;
                out_slot[1] = (log_tot / 15.0) as f32;
                out_slot[2] = ((1.0 + chips).ln() / 10.0) as f32;
                out_slot[3] = ((1.0 + mult).ln() / 10.0) as f32;
                out_slot[4] = (total / rem_chips).clamp(0.0, 2.0) as f32;
                out_slot[5] = if total >= rem_chips { 1.0 } else { 0.0 };
                out_slot[6] = if sc_res.debuffed { 1.0 } else { 0.0 };
                out_slot[7] = ((log_tot - base_log) / 5.0).clamp(-2.0, 2.0) as f32;
                return log_tot;
            }
            0.0
        };

        if *sv == 1 && !selected.is_empty() {
            let stop_base = max_h * D_POINTER_PREVIEW;
            base_log_total = eval_play(
                &selected,
                &mut prev[stop_base..stop_base + D_POINTER_PREVIEW],
                0.0,
            );
            prev[stop_base + 7] = 0.0;
        }
        for j in 0..max_h {
            if cm[j] == 1 {
                selected.push(j);
                let base = j * D_POINTER_PREVIEW;
                eval_play(
                    &selected,
                    &mut prev[base..base + D_POINTER_PREVIEW],
                    base_log_total,
                );
                selected.pop();
            }
        }
    }
}
fn compute_hand_potential(
    sel: &[usize],
    n_hand: usize,
    rem_budget: usize,
    card_rank: &[u8],
    card_suit: &[u8],
    card_wild: &[bool],
) -> (usize, bool, bool, usize) {
    let mut in_sel = [false; 64];
    let mut s_rank = [0usize; 13];
    let mut s_suit = [0usize; 4];
    let mut s_wild = 0usize;
    let mut s_valid = 0usize;
    for &idx in sel {
        if idx < n_hand {
            in_sel[idx] = true;
            let r = card_rank[idx] as usize;
            let s = card_suit[idx] as usize;
            if r < 13 {
                s_rank[r] += 1;
                s_valid += 1;
            }
            if card_wild[idx] {
                s_wild += 1;
            } else if s < 4 {
                s_suit[s] += 1;
            }
        }
    }

    let mut r_rank = [0usize; 13];
    let mut r_suit = [0usize; 4];
    let mut r_wild = 0usize;
    let mut r_sr = [[0usize; 13]; 4];
    for i in 0..n_hand {
        if in_sel[i] {
            continue;
        }
        let r = card_rank[i] as usize;
        let s = card_suit[i] as usize;
        if r < 13 {
            r_rank[r] += 1;
            if card_wild[i] {
                r_wild += 1;
                for su in 0..4 {
                    r_sr[su][r] += 1;
                }
            } else if s < 4 {
                r_suit[s] += 1;
                r_sr[s][r] += 1;
            }
        }
    }

    // 1. Can still complete Flush? (All non-wild selected cards share a suit u, and need <= rem_budget)
    let mut can_flush = false;
    let mut flush_suits = [false; 4];
    for u in 0..4 {
        let non_u_in_sel = s_valid.saturating_sub(s_suit[u] + s_wild);
        let have = s_suit[u] + s_wild;
        let need = 5usize.saturating_sub(have);
        if non_u_in_sel == 0 && need <= rem_budget && r_suit[u] + r_wild >= need {
            can_flush = true;
            flush_suits[u] = true;
        }
    }

    // 2. Can still complete Straight? (10 windows: A-2-3-4-5 and 2..6 up to 10..A)
    const WINDOWS: [[usize; 5]; 10] = [
        [12, 0, 1, 2, 3],
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        [3, 4, 5, 6, 7],
        [4, 5, 6, 7, 8],
        [5, 6, 7, 8, 9],
        [6, 7, 8, 9, 10],
        [7, 8, 9, 10, 11],
        [8, 9, 10, 11, 12],
    ];
    let mut can_straight = false;
    let mut can_sf = false;
    let no_dup_rank = s_rank.iter().all(|&c| c <= 1);
    if no_dup_rank {
        for win in &WINDOWS {
            let mut in_win = 0usize;
            let mut missing = 0usize;
            let mut ok = true;
            for &r in win {
                if s_rank[r] == 1 {
                    in_win += 1;
                } else if r_rank[r] > 0 {
                    missing += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && in_win == s_valid && missing <= rem_budget {
                can_straight = true;
                for u in 0..4 {
                    if !flush_suits[u] {
                        continue;
                    }
                    let mut sf_ok = true;
                    for &r in win {
                        if s_rank[r] == 0 && r_sr[u][r] == 0 {
                            sf_ok = false;
                            break;
                        }
                    }
                    if sf_ok {
                        can_sf = true;
                        break;
                    }
                }
            }
        }
    }

    // 3. Max reachable of-a-kind & Full House / Two Pair
    let mut max_kind = 1usize;
    let mut best_for_rank = [0usize; 13];
    for r in 0..13 {
        let reach = (s_rank[r] + rem_budget.min(r_rank[r])).min(5);
        best_for_rank[r] = reach;
        if reach > max_kind {
            max_kind = reach;
        }
    }
    let mut can_five = false;
    let mut can_flush_five = false;
    for r in 0..13 {
        if s_valid == s_rank[r] && best_for_rank[r] >= 5 {
            can_five = true;
            for u in 0..4 {
                if flush_suits[u] && s_rank[r] + r_sr[u][r] >= 5 {
                    can_flush_five = true;
                }
            }
        }
    }

    let mut can_fh = false;
    let mut can_flush_house = false;
    let mut can_two_pair = false;
    for r1 in 0..13 {
        for r2 in 0..13 {
            if r1 == r2 {
                continue;
            }
            let n3 = 3usize.saturating_sub(s_rank[r1]);
            let n2 = 2usize.saturating_sub(s_rank[r2]);
            let other = s_valid.saturating_sub(s_rank[r1] + s_rank[r2]);
            if other == 0 && n3 + n2 <= rem_budget && r_rank[r1] >= n3 && r_rank[r2] >= n2 {
                can_fh = true;
                for u in 0..4 {
                    if flush_suits[u] && r_sr[u][r1] >= n3 && r_sr[u][r2] >= n2 {
                        can_flush_house = true;
                    }
                }
            }
            if r1 < r2 {
                let p1 = 2usize.saturating_sub(s_rank[r1]);
                let p2 = 2usize.saturating_sub(s_rank[r2]);
                if p1 + p2 <= rem_budget && r_rank[r1] >= p1 && r_rank[r2] >= p2 {
                    can_two_pair = true;
                }
            }
        }
    }

    let pot_rank = if can_flush_five {
        11
    } else if can_flush_house {
        10
    } else if can_five {
        9
    } else if can_sf {
        8
    } else if max_kind >= 4 {
        7
    } else if can_fh {
        6
    } else if can_flush {
        5
    } else if can_straight {
        4
    } else if max_kind >= 3 {
        3
    } else if can_two_pair {
        2
    } else if max_kind >= 2 {
        1
    } else {
        0
    };
    (pot_rank, can_flush, can_straight, max_kind)
}

fn local_to_global_slot(
    t: ActionType,
    ei: usize,
    max_counts: [usize; 5],
    n_shop_jokers: usize,
    n_shop_vouchers: usize,
) -> Option<usize> {
    let off_hand = 0usize;
    let off_joker = off_hand + max_counts[0];
    let off_cons = off_joker + max_counts[1];
    let off_shop = off_cons + max_counts[2];
    let off_pack = off_shop + max_counts[3];
    match t {
        ActionType::BuyCard | ActionType::BuyAndUse => {
            (ei < max_counts[3]).then_some(off_shop + ei)
        }
        ActionType::RedeemVoucher => {
            let idx = n_shop_jokers + ei;
            (idx < max_counts[3]).then_some(off_shop + idx)
        }
        ActionType::OpenBooster => {
            let idx = n_shop_jokers + n_shop_vouchers + ei;
            (idx < max_counts[3]).then_some(off_shop + idx)
        }
        ActionType::SellJoker | ActionType::SwapJokersLeft | ActionType::SwapJokersRight => {
            (ei < max_counts[1]).then_some(off_joker + ei)
        }
        ActionType::SellConsumable | ActionType::UseConsumable => {
            (ei < max_counts[2]).then_some(off_cons + ei)
        }
        ActionType::PickPackCard => (ei < max_counts[4]).then_some(off_pack + ei),
        ActionType::SwapHandLeft | ActionType::SwapHandRight => {
            (ei < max_counts[0]).then_some(off_hand + ei)
        }
        _ => None,
    }
}

fn global_to_local_entity(
    t: ActionType,
    slot: usize,
    max_counts: [usize; 5],
    n_shop_jokers: usize,
    n_shop_vouchers: usize,
) -> usize {
    let off_hand = 0usize;
    let off_joker = off_hand + max_counts[0];
    let off_cons = off_joker + max_counts[1];
    let off_shop = off_cons + max_counts[2];
    let off_pack = off_shop + max_counts[3];
    match t {
        ActionType::BuyCard | ActionType::BuyAndUse => slot.saturating_sub(off_shop),
        ActionType::RedeemVoucher => slot.saturating_sub(off_shop + n_shop_jokers),
        ActionType::OpenBooster => slot.saturating_sub(off_shop + n_shop_jokers + n_shop_vouchers),
        ActionType::SellJoker | ActionType::SwapJokersLeft | ActionType::SwapJokersRight => {
            slot.saturating_sub(off_joker)
        }
        ActionType::SellConsumable | ActionType::UseConsumable => slot.saturating_sub(off_cons),
        ActionType::PickPackCard => slot.saturating_sub(off_pack),
        ActionType::SwapHandLeft | ActionType::SwapHandRight => slot.saturating_sub(off_hand),
        _ => 0,
    }
}

