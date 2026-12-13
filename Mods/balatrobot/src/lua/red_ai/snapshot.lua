-- 将玩家当前局面映射到 Jackdaw 的单局快照；每次从游戏对象读取，支持中途接管。
local function fields(t, names)
  local out = {}
  for key in names:gmatch("%S+") do out[key] = t[key] end
  return out
end

local function keys(t, filter)
  local out = {}
  for k,v in pairs(t or {}) do
    if v and (not filter or filter(k)) then out[#out+1] = k end
  end
  table.sort(out)
  return out
end

local function card(c, area)
  local a = c.ability
  local ability = fields(a, "mult h_mult h_x_mult h_dollars p_dollars t_mult t_chips x_mult h_size d_size extra_value perma_bonus bonus hands_played_at_create extra invis_rounds caino_xmult yorick_discards burnt_hand loyalty_remaining to_do_poker_hand couponed played_this_ante perma_debuff queue_negative_removal")
  if a.forced_selection then ability.forced_selection = true end
  local out = {center=c.config.center.key,sort_id=c.sort_id,ability=ability,
    facing=(area=="deck" or area=="discard") and "front" or c.facing,
    seal=c.seal,debuff=not not c.debuff,added_to_deck=not not c.added_to_deck,
    stickers={eternal=not not a.eternal,perishable=not not a.perishable,
      perish_tally=a.perishable and a.perish_tally or nil,rental=not not a.rental,pinned=not not c.pinned},
    costs=fields(c,"cost base_cost sell_cost extra_cost")}
  if c.base and c.base.suit and c.base.value then
    out.front=c.config.card_key
    out.base=fields(c.base,"id value suit nominal face_nominal original_value suit_nominal suit_nominal_original times_played")
    out.base.times_played=out.base.times_played or 0
  end
  if c.edition then
    out.edition=fields(c.edition,"type foil holo polychrome negative chips mult x_mult")
  end
  return out
end

local function phase()
  local names={BLIND_SELECT="blind_select",SELECTING_HAND="selecting_hand",ROUND_EVAL="round_eval",SHOP="shop",
    SMODS_BOOSTER_OPENED="pack_opening",TAROT_PACK="pack_opening",PLANET_PACK="pack_opening",
    SPECTRAL_PACK="pack_opening",STANDARD_PACK="pack_opening",BUFFOON_PACK="pack_opening"}
  for k,v in pairs(names) do if G.STATE==G.STATES[k] then return v end end
end

local function cash_ready()
  for _,box in ipairs(G.I.UIBOX) do
    if not box.REMOVED and box:get_UIE_by_ID("cash_out_button") then return true end
  end
end

return function()
  if not G or G.STAGE~=G.STAGES.RUN or G.OVERLAY_MENU or not G.STATE_COMPLETE then return end
  local p=phase()
  local g=G.GAME
  if not p or g.won or not g.selected_back or g.challenge or g.selected_back.effect.center.key=="b_challenge" then return end
  if G.CONTROLLER and (G.CONTROLLER.locked or G.CONTROLLER.dragging and G.CONTROLLER.dragging.target) then return end
  local areas, maxid={},0
  for _,name in ipairs({"hand","jokers","consumables","shop_jokers","shop_vouchers","shop_booster","pack_cards","play","discard","deck"}) do
    local area=G[name=="consumables" and "consumeables" or name]
    local rows={}
    if area and not area.REMOVED then
      for _,c in ipairs(area.cards) do
        rows[#rows+1]=card(c,name)
        maxid=math.max(maxid,c.sort_id)
      end
    end
    areas[name]=rows
  end
  if #areas.play>0 or (p=="selecting_hand" and #areas.hand==0)
    or (p=="shop" and not G.shop_jokers) or (p=="pack_opening" and #areas.pack_cards==0)
    or (p=="round_eval" and (not G.round_eval or not cash_ready())) then return end
  local game=fields(g,"bankrupt_at base_reroll_cost blind_on_deck chips discount_percent dollars ecto_minus edition_rate first_shop_buffoon hands_played inflation interest_amount interest_cap joker_rate last_hand_played last_tarot_planet pack_size perishable_rounds planet_rate playing_card_rate rental_rate round skips spectral_rate starting_deck_size tarot_rate unused_discards")
  game.first_shop_buffoon=not not game.first_shop_buffoon
  game.shop_joker_max=g.shop.joker_max
  game.probabilities_normal=g.probabilities.normal
  game.hand_size=G.hand.config.card_limit
  game.hand_sort=G.hand.config.sort or "desc"
  game.joker_slots=G.jokers.config.card_limit
  game.consumable_slots=G.consumeables.config.card_limit
  game.orbital_choices={}
  for ante,v in pairs(g.orbital_choices or {}) do game.orbital_choices[tostring(ante)]=v end
  local cr=fields(g.current_round,"hands_left discards_left hands_played discards_used reroll_cost reroll_cost_increase free_rerolls jokers_purchased voucher most_played_poker_hand")
  if type(cr.voucher) == "table" then
    local vouchers = cr.voucher
    cr.voucher = nil
    for _,key in ipairs(vouchers) do
      if vouchers.spawn[key] then cr.voucher = key; break end
    end
  end
  for _,k in ipairs({"idol_card","mail_card","ancient_card","castle_card"}) do
    cr[k]=fields(g.current_round[k] or {}, k=="idol_card" and "suit rank id" or k=="mail_card" and "rank id" or "suit")
  end
  local rr=fields(g.round_resets,"hands discards reroll_cost temp_reroll_cost temp_handsize ante blind_ante blind_states blind_choices blind_tags boss_rerolled")
  local hands,tags,usage,streams={},{},{},{}
  for k,v in pairs(g.hands) do hands[k]=fields(v,"chips level mult played played_this_round visible") end
  for _,t in ipairs(g.tags or {}) do tags[#tags+1]={key=t.key} end
  for k,v in pairs(g.consumeable_usage or {}) do usage[k]=v.count end
  for k,v in pairs(g.pseudorandom) do if k~="hashed_seed" and type(v)=="number" then streams[k]=v end end
  local blind=g.blind
  local b=fields(blind,"chips mult dollars mouth_hand discards_sub hands_sub")
  b.key=blind.config.blind.key or ""
  b.boss=not not blind.boss
  b.disabled=not not blind.disabled
  b.triggered=not not blind.triggered
  b.prepped=not not blind.prepped
  b.eye_hands=keys(blind.hands)
  b.mouth_hand=blind.only_hand
  local start=fields(g.starting_params,"dollars hand_size discards hands reroll_cost joker_slots consumable_slots ante_scaling")
  start.no_faces=not not g.starting_params.no_faces
  start.erratic_suits_and_ranks=not not g.starting_params.erratic_suits_and_ranks
  local pack
  if p=="pack_opening" then
    local opened=SMODS.OPENED_BOOSTER
    local kind=opened and opened.config.center.kind
    if not kind then
      for state,k in pairs({TAROT_PACK="Arcana",PLANET_PACK="Celestial",SPECTRAL_PACK="Spectral",STANDARD_PACK="Standard",BUFFOON_PACK="Buffoon"}) do
        if G.STATES[state]==G.STATE then kind=k end
      end
    end
    if not kind then return end
    local dealt={}
    for _,c in ipairs(areas.hand) do dealt[#dealt+1]=c.sort_id end
    table.sort(dealt)
    pack={kind=kind,choices_remaining=g.pack_choices,dealt=dealt,return_phase=G.shop and "shop" or "blind_select"}
  end
  return {schema="jackdaw.snapshot/1",phase=p,run={back=g.selected_back.effect.center.key,seed=g.pseudorandom.seed,stake=g.stake,win_ante=g.win_ante,won=false},
    areas=areas,game=game,current_round=cr,starting_params=start,round_resets=rr,
    round_bonus=fields(g.round_bonus,"discards next_hands"),modifiers=g.modifiers,hands=hands,blind=b,tags=tags,pack=pack,
    sets={banned_keys=keys(g.banned_keys),used_vouchers=keys(g.used_vouchers),pool_flags=g.pool_flags,
      used_jokers=keys(g.used_jokers,function(k) return k:match("^[jcv]_") and k~="c_base" end),bosses_used=g.bosses_used},
    consumeable_usage={by_key=usage,totals=g.consumeable_usage_total or {}},
    rng={seed=g.pseudorandom.seed,hashed_seed=g.pseudorandom.hashed_seed,streams=streams},
    sim={hand_last_poll_size=G.hand.config.last_poll_size or 0,last_blind_was_boss=g.last_blind and not not g.last_blind.boss or false,
      next_sort_id=math.max(maxid,G.sort_id or 0)+1,pending_cashout=p=="round_eval" and g.current_round.dollars or 0,
      pending_deck_bottom={},pending_tag_packs={},shop_d6ed=not not g.shop_d6ed,shop_free=not not g.shop_free,
      tag_history=g.red_ai_tags or {}}}
end
