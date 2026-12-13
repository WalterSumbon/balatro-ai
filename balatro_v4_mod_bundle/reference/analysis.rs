//! 枚举可见子集，牌型与计分位置共用引擎判定。
use jackdaw_core::area::Cards;
use jackdaw_core::card::{Card, Facing, Suit};
use jackdaw_core::hand_eval::HandType;
use jackdaw_data::centers;

/// The detection flags `get_hand_eval_flags` reads from the jokers (non-debuffed only). Splash
/// and Pareidolia don't change detection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Flags {
    pub four_fingers: bool,
    pub shortcut: bool,
    pub smeared: bool,
    pub splash: bool,
}

impl Flags {
    pub fn from_jokers(jokers: Cards<'_>) -> Flags {
        let mut f = Flags::default();
        for j in jokers
            .iter()
            .filter(|j| !j.debuff && j.facing == Facing::Front)
        {
            match j.center {
                centers::J_FOUR_FINGERS => f.four_fingers = true,
                centers::J_SHORTCUT => f.shortcut = true,
                centers::J_SPLASH => f.splash = true,
                centers::J_SMEARED => f.smeared = true,
                _ => {}
            }
        }
        f
    }
}

/// [`Card::flush_suits`] with the Wild Card test on the center id (`m_wild` is the only center
/// named "Wild Card"; `flush_bits_are_flush_suits` checks both).
fn flush_bits(c: &Card, smeared: bool) -> u8 {
    let Some(base) = c.base.as_ref() else {
        return 0;
    };
    if c.is_stone() {
        return 0;
    }
    if !c.debuff && c.center == centers::M_WILD {
        return 0b1111;
    }
    let table = if smeared { &SMEARED_BITS } else { &SUIT_BITS };
    table[base.suit as usize]
}

/// [`Suit::flush_bit`] by `suit as usize` (Hearts, Diamonds, Clubs, Spades), a load instead
/// of a jump per card.
const SUIT_BITS: [u8; 4] = [2, 8, 4, 1];
/// The flush bits of a suit's colour (Smeared Joker), by `suit as usize`.
const SMEARED_BITS: [u8; 4] = [2 | 8, 2 | 8, 4 | 1, 4 | 1];

/// The hand types present and the best one (`None` for no face-up cards, Python's `""`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HandAnalysis {
    /// `full_results[hand]` is non-empty, by [`HandType::index`].
    pub types: [bool; 12],
    pub best: Option<HandType>,
}

/// `_analyze_draws(hand)` over the face-up cards.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Draws {
    pub flush_proximity: f64,
    pub straight_proximity: f64,
    /// The suit with the most cards (first seen on a tie), `None` for Python's `""`.
    pub best_flush_suit: Option<Suit>,
    pub best_flush_count: usize,
    /// The ranks that would extend the best run, as bits by rank id.
    pub straight_gap_ranks: u16,
}

/// 以位置递增顺序遍历子集，避免手牌长度受位掩码字宽限制。
pub(crate) fn subsets(indices: &[usize], max: usize, mut visit: impl FnMut(&[usize])) {
    fn walk(
        rest: &[usize],
        picks: &mut [usize; 5],
        depth: usize,
        max: usize,
        visit: &mut impl FnMut(&[usize]),
    ) {
        if depth == max {
            return;
        }
        for (i, &pos) in rest.iter().enumerate() {
            picks[depth] = pos;
            visit(&picks[..=depth]);
            walk(&rest[i + 1..], picks, depth + 1, max, visit);
        }
    }
    walk(indices, &mut [0; 5], 0, max.min(5), &mut visit);
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Analyzer {
    pub scoring: Vec<bool>,
}

impl Analyzer {
    pub fn analyze(&mut self, cards: Cards<'_>, flags: Flags) -> HandAnalysis {
        use jackdaw_core::hand_eval::{EvalCard, EvalFlags, get_poker_hand_info};
        let visible: Vec<_> = cards
            .iter()
            .enumerate()
            .filter(|(_, c)| c.facing == Facing::Front && c.base.is_some())
            .map(|(i, _)| i)
            .collect();
        let forced = cards.iter().position(|c| c.ability.forced_selection);
        let mut result = HandAnalysis::default();
        self.scoring.clear();
        self.scoring.resize(cards.len(), false);
        let mut best = (usize::MAX, 0.0);
        let mut hand = [EvalCard {
            id: None,
            flush_suits: 0,
            nominal: 0.0,
        }; 5];
        subsets(&visible, 5, |sel| {
            if forced.is_some_and(|f| !sel.contains(&f)) {
                return;
            }
            for (slot, &i) in hand.iter_mut().zip(sel) {
                let c = &cards[i];
                *slot = EvalCard {
                    id: c.base.filter(|_| !c.is_stone()).map(|b| b.id()),
                    flush_suits: flush_bits(c, flags.smeared),
                    nominal: if c.is_stone() {
                        0.0
                    } else {
                        c.get_nominal(false)
                    },
                };
            }
            let info = get_poker_hand_info(
                &hand[..sel.len()],
                EvalFlags {
                    four_fingers: flags.four_fingers,
                    shortcut: flags.shortcut,
                },
            );
            let Some(ht) = info.hand else { return };
            result.types[ht.index()] = true;
            let scores =
                |i: usize| flags.splash || info.scoring.contains(i) || cards[sel[i]].is_stone();
            let strength = (0..sel.len())
                .filter(|&i| scores(i))
                .map(|i| {
                    if cards[sel[i]].is_stone() {
                        50.0
                    } else {
                        hand[i].nominal
                    }
                })
                .sum::<f64>();
            if ht.index() < best.0 || (ht.index() == best.0 && strength > best.1) {
                best = (ht.index(), strength);
                result.best = Some(ht);
                self.scoring.fill(false);
                for (i, &pos) in sel.iter().enumerate() {
                    self.scoring[pos] = scores(i);
                }
            }
        });
        result
    }
}

/// `_analyze_draws(_face_up(cards))`: raw base suits and ranks, without Stone cards (the
/// player's view: a Stone shows no rank or suit).
pub(crate) fn analyze_draws(cards: Cards<'_>) -> Draws {
    let mut seen: [Suit; 4] = [Suit::Hearts; 4];
    let mut n_seen = 0;
    let mut counts = [0usize; 4];
    let mut ranks = 0u16;
    let mut any = false;
    for c in cards.iter().filter(|c| c.facing != Facing::Back) {
        any = true;
        let Some(b) = c.base else { continue };
        if c.is_stone() {
            continue;
        }
        let s = b.suit as usize;
        if counts[s] == 0 {
            seen[n_seen] = b.suit;
            n_seen += 1;
        }
        counts[s] += 1;
        ranks |= 1 << b.id();
    }
    if !any {
        return Draws::default();
    }
    // max(suit_counts, key=suit_counts.get): the first suit seen with the most cards.
    let mut best_suit = None;
    let mut best_count = 0;
    for &s in &seen[..n_seen] {
        if best_suit.is_none() || counts[s as usize] > best_count {
            best_suit = Some(s);
            best_count = counts[s as usize];
        }
    }
    let flush_proximity = py_min(best_count as f64 / 5.0, 1.0);

    if ranks & (1 << 14) != 0 {
        ranks |= 1 << 1; // Ace low
    }
    // The longest run of consecutive ranks; the lowest one on a tie. Each run of set bits,
    // lowest first, replaces the best only when strictly longer.
    let (mut best_run, mut best_start) = (0i32, 0i32);
    let mut rest = u32::from(ranks);
    while rest != 0 {
        let start = rest.trailing_zeros();
        let len = (!(rest >> start)).trailing_zeros();
        if len as i32 > best_run {
            best_run = len as i32;
            best_start = start as i32;
        }
        rest &= !(((1u32 << len) - 1) << start);
    }
    let straight_proximity = py_min(f64::from(best_run) / 5.0, 1.0);

    let mut gaps = 0u16;
    if best_run >= 3 {
        let run_end = best_start + best_run - 1;
        let mut push = |r: i32| {
            if (2..=14).contains(&r) && ranks & (1 << r) == 0 {
                gaps |= 1 << r;
            }
        };
        // range(best_start - 1, max(best_start - 3, 0), -1)
        let mut r = best_start - 1;
        while r > (best_start - 3).max(0) {
            push(r);
            r -= 1;
        }
        // range(run_end + 1, min(run_end + 3, 15))
        for r in run_end + 1..(run_end + 3).min(15) {
            push(r);
        }
    }
    Draws {
        flush_proximity,
        straight_proximity,
        best_flush_suit: best_suit,
        best_flush_count: best_count,
        straight_gap_ranks: gaps,
    }
}

/// Python's `min(a, b)`: `a` unless `b < a`.
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `max(a, b)`: `a` unless `b > a`.
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// 保留独立的补牌分析参考实现，验证公开明牌统计。
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

    pub(crate) fn analyze_draws(cards: Cards<'_>) -> Draws {
        let mut seen: [Suit; 4] = [Suit::Hearts; 4];
        let mut n_seen = 0;
        let mut counts = [0usize; 4];
        let mut ranks = 0u16;
        let mut any = false;
        for c in cards.iter().filter(|c| c.facing != Facing::Back) {
            any = true;
            let Some(b) = c.base.filter(|_| !c.is_stone()) else {
                continue;
            };
            let s = b.suit as usize;
            if counts[s] == 0 {
                seen[n_seen] = b.suit;
                n_seen += 1;
            }
            counts[s] += 1;
            ranks |= 1 << b.id();
        }
        if !any {
            return Draws::default();
        }
        // max(suit_counts, key=suit_counts.get): the first suit seen with the most cards.
        let mut best_suit = None;
        let mut best_count = 0;
        for &s in &seen[..n_seen] {
            if best_suit.is_none() || counts[s as usize] > best_count {
                best_suit = Some(s);
                best_count = counts[s as usize];
            }
        }
        let flush_proximity = py_min(best_count as f64 / 5.0, 1.0);

        if ranks & (1 << 14) != 0 {
            ranks |= 1 << 1; // Ace low
        }
        // The longest run of consecutive ranks; the lowest one on a tie.
        let (mut best_run, mut best_start) = (0i32, 0i32);
        let (mut run, mut start) = (0i32, 0i32);
        let mut prev: Option<i32> = None;
        for r in 1..=14i32 {
            if ranks & (1 << r) == 0 {
                continue;
            }
            if prev != Some(r - 1) {
                run = 1;
                start = r;
            } else {
                run += 1;
            }
            if run > best_run {
                best_run = run;
                best_start = start;
            }
            prev = Some(r);
        }
        let straight_proximity = py_min(f64::from(best_run) / 5.0, 1.0);

        let mut gaps = 0u16;
        if best_run >= 3 {
            let run_end = best_start + best_run - 1;
            let mut push = |r: i32| {
                if (2..=14).contains(&r) && ranks & (1 << r) == 0 {
                    gaps |= 1 << r;
                }
            };
            // range(best_start - 1, max(best_start - 3, 0), -1)
            let mut r = best_start - 1;
            while r > (best_start - 3).max(0) {
                push(r);
                r -= 1;
            }
            // range(run_end + 1, min(run_end + 3, 15))
            for r in run_end + 1..(run_end + 3).min(15) {
                push(r);
            }
        }
        Draws {
            flush_proximity,
            straight_proximity,
            best_flush_suit: best_suit,
            best_flush_count: best_count,
            straight_gap_ranks: gaps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::card::{Card, CostContext};
    use jackdaw_data::card_by_key;

    fn card(key: &str, sort_id: u32) -> Card {
        Card::new(
            sort_id,
            centers::C_BASE,
            card_by_key(key),
            0.0,
            &CostContext::default(),
        )
    }

    fn hand(keys: &[&str]) -> Vec<Card> {
        keys.iter()
            .enumerate()
            .map(|(i, k)| card(k, i as u32 + 1))
            .collect()
    }

    fn analyze(cards: &[Card], flags: Flags) -> (HandAnalysis, Vec<bool>) {
        let mut a = Analyzer::default();
        let r = a.analyze(Cards::from_slice(cards), flags);
        (r, a.scoring)
    }

    #[test]
    fn suit_bit_tables_follow_the_suits() {
        for s in Suit::ALL {
            assert_eq!(SUIT_BITS[s as usize], s.flush_bit());
            let colour = Suit::ALL
                .into_iter()
                .filter(|t| t.is_red() == s.is_red())
                .fold(0, |acc, t| acc | t.flush_bit());
            assert_eq!(SMEARED_BITS[s as usize], colour);
        }
    }

    #[test]
    fn flush_bits_are_flush_suits() {
        let wild: Vec<_> = jackdaw_data::CENTERS
            .iter()
            .enumerate()
            .filter(|(_, c)| c.name == "Wild Card")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(wild, [usize::from(centers::M_WILD.0)]);
        for center in 0..jackdaw_data::CENTERS.len() {
            for front in 0..52u8 {
                for debuff in [false, true] {
                    for smeared in [false, true] {
                        let mut c = card("S_A", 1);
                        c.base = Some(jackdaw_core::card::set_base(
                            None,
                            jackdaw_data::CardId(front),
                            true,
                        ));
                        c.center = jackdaw_data::CenterId(center as u16);
                        c.debuff = debuff;
                        assert_eq!(flush_bits(&c, smeared), c.flush_suits(smeared));
                        c.base = None;
                        assert_eq!(flush_bits(&c, smeared), c.flush_suits(smeared));
                    }
                }
            }
        }
    }

    /// A random area: up to 10 cards, often sharing ranks or suits or running in sequence, with
    /// random enhancements (Wild, Stone, ...), debuffs, face-down cards, changed suits and ranks
    /// (the original suit nominal kept), jokers without a base and repeated sort ids.
    fn random_cards(rng: &mut crate::gym::Xoshiro256) -> Vec<Card> {
        use jackdaw_core::card::{Base, Rank, set_base};
        let n = rng.below(11) as usize;
        let mode = rng.below(4);
        let start = rng.below(13) as usize;
        let pool: Vec<u64> = (0..1 + rng.below(4)).map(|_| rng.below(52)).collect();
        let suits = [rng.below(4) as usize, rng.below(4) as usize];
        let enhancements = [
            centers::C_BASE,
            centers::M_WILD,
            centers::M_STONE,
            centers::M_GLASS,
            centers::M_BONUS,
            centers::J_JOKER,
        ];
        let mut cards = Vec::new();
        for i in 0..n {
            let (suit, rank) = match mode {
                0 => (rng.below(4) as usize, rng.below(13) as usize),
                1 => {
                    let f = pool[rng.below(pool.len() as u64) as usize] as usize;
                    (f / 13, f % 13)
                }
                2 => (suits[rng.below(2) as usize], (start + i) % 13),
                _ => (suits[0], rng.below(13) as usize),
            };
            let front = Base::front_for(Suit::ALL[suit], Rank::ALL[rank]);
            let ids = if rng.below(3) == 0 { 4 } else { 5000 };
            let sort_id = 1 + rng.below(ids) as u32;
            let mut c = card("S_A", sort_id);
            c.base = Some(set_base(None, front, true));
            let kinds = if rng.below(2) == 0 { 1 } else { 6 };
            let center = enhancements[rng.below(kinds) as usize];
            c.center = center;
            if center == centers::J_JOKER {
                c.base = None;
            }
            if let Some(b) = c.base.as_mut() {
                if rng.below(8) == 0 {
                    b.suit = Suit::ALL[rng.below(4) as usize];
                }
                if rng.below(8) == 0 {
                    b.value = Rank::ALL[rng.below(13) as usize];
                }
            }
            c.debuff = rng.below(5) == 0;
            if rng.below(7) == 0 {
                c.facing = Facing::Back;
            }
            cards.push(c);
        }
        cards
    }

    #[test]
    fn matches_the_reference_on_random_areas() {
        let mut rng = crate::gym::Xoshiro256::seed_from_u64(3);
        for _ in 0..200_000 {
            let cards = random_cards(&mut rng);
            let area = Cards::from_slice(&cards);
            assert_eq!(
                analyze_draws(area),
                reference::analyze_draws(area),
                "{cards:?}"
            );
        }
    }

    #[test]
    fn three_pairs_make_two_pair_from_the_highest_two() {
        // Python takes len(_2) >= 2; Lua (and jackdaw_core::hand_eval) needs exactly two.
        let cards = hand(&["H_2", "S_2", "H_9", "C_9", "D_K", "S_K", "C_5", "D_7"]);
        let (r, scoring) = analyze(&cards, Flags::default());
        assert_eq!(r.best, Some(HandType::TwoPair));
        assert!(r.types[HandType::Pair.index()]);
        assert!(!r.types[HandType::Flush.index()], "only two hearts");
        assert_eq!(
            scoring,
            [false, false, true, true, true, true, false, false],
            "the kings and nines"
        );
    }

    #[test]
    fn visible_subsets() {
        for (keys, best) in [
            (
                vec!["H_4", "S_4", "C_4", "D_4", "H_4", "S_4"],
                HandType::FiveOfAKind,
            ),
            (
                vec!["H_4", "S_4", "C_4", "D_8", "H_8", "S_8"],
                HandType::FullHouse,
            ),
            (
                vec!["H_A", "S_2", "C_3", "D_4", "H_5", "S_9"],
                HandType::Straight,
            ),
            (
                vec!["H_2", "H_4", "H_6", "H_8", "H_K", "C_3", "S_7", "D_Q"],
                HandType::Flush,
            ),
        ] {
            let (r, scoring) = analyze(&hand(&keys), Flags::default());
            assert_eq!(r.best, Some(best));
            assert_eq!(scoring.iter().filter(|&&v| v).count(), 5);
        }
    }

    #[test]
    fn face_down_cards_are_left_out() {
        let mut cards = hand(&["H_9", "S_9", "C_3"]);
        cards[1].facing = Facing::Back;
        let (r, scoring) = analyze(&cards, Flags::default());
        assert_eq!(r.best, Some(HandType::HighCard));
        assert_eq!(scoring, [true, false, false]);
        cards.iter_mut().for_each(|c| c.facing = Facing::Back);
        let (r, scoring) = analyze(&cards, Flags::default());
        assert_eq!(r, HandAnalysis::default());
        assert_eq!(scoring, [false, false, false]);
    }

    #[test]
    fn draws_find_runs_and_gaps() {
        let cards = hand(&["H_5", "S_6", "C_7", "D_K", "H_2"]);
        let d = analyze_draws(Cards::from_slice(&cards));
        assert_eq!(d.best_flush_suit, Some(Suit::Hearts));
        assert_eq!(d.best_flush_count, 2);
        assert_eq!(d.straight_proximity, 3.0 / 5.0);
        // Run 5-6-7: below 4 and 3, above 8 and 9.
        let want = (1 << 3) | (1 << 4) | (1 << 8) | (1 << 9);
        assert_eq!(d.straight_gap_ranks, want);
    }

    #[test]
    fn ace_low_run_has_no_gap_below() {
        let cards = hand(&["H_A", "S_2", "C_3"]);
        let d = analyze_draws(Cards::from_slice(&cards));
        assert_eq!(d.straight_gap_ranks, (1 << 4) | (1 << 5));
    }
}
