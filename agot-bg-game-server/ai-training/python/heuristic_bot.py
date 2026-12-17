from __future__ import annotations

from typing import Optional

import numpy as np

# Exact offsets from ai-training/actionSpace.ts
NUM_MICRO_PHASES = 29
NUM_ORDERS = 15
NUM_HOUSE_CARDS = 7
MAX_BID_AMOUNT = 20
NUM_BIDS = MAX_BID_AMOUNT + 1  # 21
NUM_CHOICES = 6
NUM_UNIT_ACTIONS = 5

# MicroPhase enum values from ai-training/actionSpace.ts
PHASE_PLACE_ORDER = 0
PHASE_RAVEN_MODE = 1
PHASE_RAVEN_PICK_REGION = 2
PHASE_RAVEN_PICK_ORDER = 3
PHASE_SEE_TOP_WILDLING = 4
PHASE_RAID_PICK_ORIGIN = 5
PHASE_RAID_PICK_TARGET = 6
PHASE_MARCH_PICK_ORIGIN = 7
PHASE_MARCH_ASSIGN_UNIT = 8
PHASE_MARCH_LEAVE_PT = 9
PHASE_DECLARE_SUPPORT = 10
PHASE_CHOOSE_HOUSE_CARD = 11
PHASE_USE_VSB = 12
PHASE_CP_PICK_REGION = 13
PHASE_CP_CHOOSE_MODE = 14
PHASE_MUSTER_PICK_ORIGIN = 15
PHASE_MUSTER_ACTION = 16
PHASE_BID = 17
PHASE_RESOLVE_TIES = 18
PHASE_RECONCILE_PICK_REGION = 19
PHASE_RECONCILE_PICK_UNIT_TYPE = 20
PHASE_SIMPLE_CHOICE = 21
PHASE_SELECT_REGION = 22
PHASE_SELECT_UNITS_PICK_REGION = 23
PHASE_SELECT_UNITS_PICK_TYPE = 24
PHASE_SELECT_HOUSE_CARD = 25
PHASE_SELECT_ORDERS = 26
PHASE_SELECT_WESTEROS_CARD = 27
PHASE_DISTRIBUTE_PT = 28

# Order slot preferences (actionSpace orderIdx = orderId - 1, from orders.ts)
_MARCH_ORDERS = (2, 1, 0)       # March +1*, March 0, March -1
_DEFENSE_ORDERS = (5, 4, 3)     # Defense +2*, Defense +1, Defense +1
_SUPPORT_ORDERS = (8, 7, 6)     # Support +1*, Support 0, Support 0
_CP_ORDERS = (11, 10, 9)        # CP*, CP, CP
_RAID_ORDERS = (14, 13, 12)     # Raid*, Raid, Raid


def _pick_first_legal(
    mask_row: np.ndarray,
    candidates: tuple[int, ...] | list[int],
    rng: np.random.Generator,
) -> int:
    for idx in candidates:
        if 0 <= idx < mask_row.shape[0] and mask_row[idx] > 0:
            return int(idx)
    legal = np.flatnonzero(mask_row > 0)
    return int(legal[int(rng.integers(len(legal)))])


def _pick_place_order(
    reg: np.ndarray,
    mask_row: np.ndarray,
    me: int,
    p: int,
    dyn: int,
    adjacency: Optional[np.ndarray],
    rng: np.random.Generator,
) -> int:
    focus_col = reg[:, dyn + 18]
    focus_idx = int(np.argmax(focus_col)) if float(focus_col.max()) > 0.5 else -1

    if focus_idx < 0:
        prefs = _MARCH_ORDERS + _CP_ORDERS + _SUPPORT_ORDERS + _DEFENSE_ORDERS + _RAID_ORDERS
        return _pick_first_legal(mask_row, prefs, rng)

    is_sea = reg[focus_idx, 1] > 0.5
    is_port = reg[focus_idx, 2] > 0.5
    castle_lvl = float(reg[focus_idx, 3]) * 2.0
    supply_icons = float(reg[focus_idx, 4]) * 2.0
    crown_icons = float(reg[focus_idx, 5]) * 2.0

    stand_foot = float(reg[focus_idx, dyn + 2]) * 4.0
    stand_knight = float(reg[focus_idx, dyn + 3]) * 4.0
    stand_siege = float(reg[focus_idx, dyn + 4]) * 2.0
    stand_ship = float(reg[focus_idx, dyn + 5]) * 4.0
    standing_units = stand_foot + stand_knight + stand_siege + stand_ship

    adj_unowned_castle = False
    adj_enemy_army = False
    if adjacency is not None and adjacency.shape[0] == reg.shape[0]:
        nbrs = np.flatnonzero(adjacency[focus_idx] > 0.0)
        for nb in nbrs:
            nb_mine = reg[nb, 6 + p + 1 + me] > 0.5
            nb_castle = reg[nb, 3] * 2.0
            nb_units = (
                reg[nb, dyn + 2] * 4.0
                + reg[nb, dyn + 3] * 4.0
                + reg[nb, dyn + 4] * 2.0
                + reg[nb, dyn + 5] * 4.0
            )
            if not nb_mine and nb_castle > 0.5:
                adj_unowned_castle = True
            if not nb_mine and nb_units >= 1.0:
                adj_enemy_army = True

    if is_sea or is_port:
        if adj_enemy_army and standing_units >= 2.0:
            prefs = _SUPPORT_ORDERS + _MARCH_ORDERS + _RAID_ORDERS + _CP_ORDERS + _DEFENSE_ORDERS
        else:
            prefs = _SUPPORT_ORDERS + _RAID_ORDERS + _MARCH_ORDERS + _CP_ORDERS + _DEFENSE_ORDERS
    elif standing_units >= 1.9 or adj_unowned_castle:
        prefs = _MARCH_ORDERS + _CP_ORDERS + _SUPPORT_ORDERS + _DEFENSE_ORDERS + _RAID_ORDERS
    elif castle_lvl > 0.5 and adj_enemy_army:
        prefs = _DEFENSE_ORDERS + _CP_ORDERS + _SUPPORT_ORDERS + _MARCH_ORDERS + _RAID_ORDERS
    elif castle_lvl > 0.5 or crown_icons > 0.5 or supply_icons > 0.5:
        prefs = _CP_ORDERS + _SUPPORT_ORDERS + _DEFENSE_ORDERS + _MARCH_ORDERS + _RAID_ORDERS
    else:
        prefs = _SUPPORT_ORDERS + _CP_ORDERS + _MARCH_ORDERS + _DEFENSE_ORDERS + _RAID_ORDERS

    return _pick_first_legal(mask_row, prefs, rng)


def _pick_march_assign_unit(
    reg: np.ndarray,
    mask_row: np.ndarray,
    me: int,
    p: int,
    dyn: int,
    region_off: int,
    num_regions: int,
    skip_idx: int,
    rng: np.random.Generator,
) -> int:
    legal_region_mask = mask_row[region_off : region_off + num_regions] > 0
    legal_regions = np.flatnonzero(legal_region_mask)
    if len(legal_regions) == 0:
        return _pick_first_legal(mask_row, (skip_idx,), rng)

    is_land = reg[legal_regions, 0]
    castle_lvl = reg[legal_regions, 3] * 2.0
    supply_icons = reg[legal_regions, 4] * 2.0
    crown_icons = reg[legal_regions, 5] * 2.0
    is_uncontrolled = reg[legal_regions, 6 + p] > 0.5
    is_mine = reg[legal_regions, 6 + p + 1 + me] > 0.5

    garrison = reg[legal_regions, dyn + 0] * 6.0
    stand_str = (
        reg[legal_regions, dyn + 2] * 4.0
        + 2.0 * (reg[legal_regions, dyn + 3] * 4.0)
        + reg[legal_regions, dyn + 5] * 4.0
    )
    enemy_strength = np.where(is_mine, 0.0, stand_str + garrison)

    # Castle-greedy tactical scoring: strongly capture empty/weak castles & neutral land,
    # avoid marching into heavily defended enemy stacks when staying is an option.
    scores = np.zeros(len(legal_regions), dtype=np.float64)
    not_mine = ~is_mine
    scores += np.where(not_mine, 10.0 * castle_lvl, 0.0)
    scores += np.where(is_uncontrolled & (is_land > 0.5), 3.0, 0.0)
    scores += np.where(not_mine, 1.5 * (supply_icons + crown_icons), 0.1)
    scores -= np.where(enemy_strength > 0.5, 4.0 * enemy_strength, 0.0)
    scores += np.where(is_mine, -0.5 + 0.25 * castle_lvl, 0.0)
    scores += rng.uniform(0.0, 1e-3, size=len(legal_regions))

    best_pos = int(np.argmax(scores))
    best_score = float(scores[best_pos])
    best_region_act = region_off + int(legal_regions[best_pos])

    if mask_row[skip_idx] > 0 and best_score < 0.0:
        return skip_idx
    return best_region_act


def _pick_highest_value_region(
    reg: np.ndarray,
    mask_row: np.ndarray,
    me: int,
    p: int,
    dyn: int,
    region_off: int,
    num_regions: int,
    prefer_enemy: bool,
    rng: np.random.Generator,
) -> Optional[int]:
    legal_regions = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
    if len(legal_regions) == 0:
        return None

    castle_lvl = reg[legal_regions, 3] * 2.0
    supply_icons = reg[legal_regions, 4] * 2.0
    crown_icons = reg[legal_regions, 5] * 2.0
    is_mine = reg[legal_regions, 6 + p + 1 + me] > 0.5
    stand_units = (
        reg[legal_regions, dyn + 2] * 4.0
        + reg[legal_regions, dyn + 3] * 4.0
        + reg[legal_regions, dyn + 4] * 2.0
        + reg[legal_regions, dyn + 5] * 4.0
    )

    if prefer_enemy:
        has_order = (
            reg[legal_regions, dyn + 10]
            + reg[legal_regions, dyn + 13]
            + reg[legal_regions, dyn + 14]
            + reg[legal_regions, dyn + 15]
        )
        scores = np.where(~is_mine, 3.0, -5.0) + 2.0 * has_order + 1.5 * (crown_icons + supply_icons) + castle_lvl
    else:
        scores = 4.0 * castle_lvl + 1.5 * (supply_icons + crown_icons) + 0.5 * stand_units

    scores = scores + rng.uniform(0.0, 1e-3, size=len(legal_regions))
    return region_off + int(legal_regions[int(np.argmax(scores))])


def select_heuristic_actions(
    region_obs: np.ndarray,
    global_obs: np.ndarray,
    action_mask: np.ndarray,
    current_player: np.ndarray,
    player_count: int,
    rng: np.random.Generator,
    adjacency: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Fast NumPy Castle-Greedy Tactical Heuristic Bot for Swords & Ravens.

    Reads exact MicroPhase, region features, combat summary, and house stats
    from stateEncoder observations and maps decisions to actionSpace offsets.
    Always returns legal actions satisfying action_mask[i, actions[i]] == 1.
    """
    batch_size, num_regions, _ = region_obs.shape
    p = int(player_count)

    # Region feature offset for dynamic block after static + home/controller one-hots
    dyn = 7 + 2 * p

    # Global feature offsets from ai-training/stateEncoder.ts
    phase_off = 3 + p
    combat_off = 42 + p
    house_stats_off = 47 + 3 * p

    # Action offsets from ai-training/actionSpace.ts
    region_off = NUM_ORDERS
    house_card_off = region_off + num_regions
    bid_off = house_card_off + NUM_HOUSE_CARDS
    choice_off = bid_off + NUM_BIDS
    unit_action_off = choice_off + NUM_CHOICES
    skip_idx = unit_action_off + NUM_UNIT_ACTIONS

    actions = np.empty(batch_size, dtype=np.int64)

    for b in range(batch_size):
        mask_row = action_mask[b]
        legal_all = np.flatnonzero(mask_row > 0)
        if len(legal_all) == 0:
            raise ValueError(f"Environment index {b} has no legal actions in action_mask")
        if len(legal_all) == 1:
            actions[b] = int(legal_all[0])
            continue

        reg = region_obs[b]
        glob = global_obs[b]
        me = int(current_player[b])
        if me < 0 or me >= p:
            me = int(np.argmax(glob[3 : 3 + p]))

        phase_slice = glob[phase_off : phase_off + NUM_MICRO_PHASES]
        phase = int(np.argmax(phase_slice)) if float(phase_slice.max()) > 0.5 else -1

        turn = float(glob[0]) * 10.0
        own_pt = float(glob[house_stats_off + me * 16 + 3]) * 20.0

        is_combat = float(glob[combat_off]) > 0.5
        atk_base = float(glob[combat_off + 1 + 2 * p]) * 15.0
        def_base = float(glob[combat_off + 2 + 2 * p]) * 15.0
        atk_card = float(glob[combat_off + 3 + 2 * p]) * 5.0
        def_card = float(glob[combat_off + 4 + 2 * p]) * 5.0

        chosen = -1

        if phase == PHASE_PLACE_ORDER:
            chosen = _pick_place_order(reg, mask_row, me, p, dyn, adjacency, rng)

        elif phase == PHASE_MARCH_ASSIGN_UNIT:
            chosen = _pick_march_assign_unit(
                reg, mask_row, me, p, dyn, region_off, num_regions, skip_idx, rng
            )

        elif phase == PHASE_MARCH_LEAVE_PT:
            focus_col = reg[:, dyn + 18]
            if float(focus_col.max()) > 0.5:
                f_idx = int(np.argmax(focus_col))
                has_value = (
                    reg[f_idx, 3] > 0.05
                    or reg[f_idx, 4] > 0.05
                    or reg[f_idx, 5] > 0.05
                )
            else:
                has_value = False
            want_yes = has_value or (own_pt > 4.0)
            prefs = (choice_off + 1, choice_off + 0) if want_yes else (choice_off + 0, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase == PHASE_MUSTER_ACTION:
            # Prefer Knight -> Upgrade Knight -> Footman -> Ship (region) -> Siege -> Upgrade Siege;
            # never pick SKIP_OR_DONE while any recruit option is legal.
            legal_ship_regions = [
                region_off + int(r)
                for r in np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
            ]
            recruit_prefs = [
                unit_action_off + 1,  # KNIGHT
                unit_action_off + 3,  # UPGRADE_KNIGHT
                unit_action_off + 0,  # FOOTMAN
                *legal_ship_regions,  # SHIP into adjacent sea/port
                unit_action_off + 2,  # SIEGE
                unit_action_off + 4,  # UPGRADE_SIEGE
            ]
            chosen = _pick_first_legal(mask_row, recruit_prefs + [skip_idx], rng)

        elif phase == PHASE_CP_CHOOSE_MODE:
            if turn <= 8.5:
                chosen = _pick_first_legal(mask_row, (choice_off + 1, choice_off + 0), rng)
            else:
                chosen = _pick_first_legal(mask_row, (choice_off + 0, choice_off + 1), rng)

        elif phase == PHASE_BID:
            legal_bids = np.flatnonzero(mask_row[bid_off : bid_off + NUM_BIDS] > 0)
            if len(legal_bids) > 0:
                if own_pt <= 0.5:
                    target_bid = 0
                else:
                    frac = float(rng.uniform(0.25, 0.40))
                    target_bid = int(round(own_pt * frac))
                    target_bid = max(1 if own_pt >= 2.0 else 0, min(target_bid, 7))
                best_bid_pos = int(np.argmin(np.abs(legal_bids - target_bid)))
                chosen = bid_off + int(legal_bids[best_bid_pos])

        elif phase == PHASE_CHOOSE_HOUSE_CARD:
            legal_cards = np.flatnonzero(mask_row[house_card_off : house_card_off + NUM_HOUSE_CARDS] > 0)
            if len(legal_cards) > 0:
                close_combat = is_combat and (abs(atk_base - def_base) <= 3.5)
                if close_combat:
                    chosen = house_card_off + int(legal_cards[-1])
                else:
                    chosen = house_card_off + int(legal_cards[len(legal_cards) // 2])

        elif phase == PHASE_USE_VSB:
            total_close = abs((atk_base + atk_card) - (def_base + def_card)) <= 2.1
            base_close = abs(atk_base - def_base) <= 2.1
            want_vsb = is_combat and (base_close or total_close)
            prefs = (choice_off + 1, choice_off + 0) if want_vsb else (choice_off + 0, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase == PHASE_RAID_PICK_TARGET:
            pick = _pick_highest_value_region(
                reg, mask_row, me, p, dyn, region_off, num_regions, prefer_enemy=True, rng=rng
            )
            chosen = pick if pick is not None else _pick_first_legal(mask_row, (skip_idx,), rng)

        elif phase == PHASE_DECLARE_SUPPORT:
            atk_is_me = float(glob[combat_off + 1 + me]) > 0.5
            def_is_me = float(glob[combat_off + 1 + p + me]) > 0.5
            if atk_is_me:
                prefs = (choice_off + 1, choice_off + 0, choice_off + 2)
            elif def_is_me:
                prefs = (choice_off + 2, choice_off + 0, choice_off + 1)
            else:
                prefs = (choice_off + 0, choice_off + 2, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase in (PHASE_RECONCILE_PICK_UNIT_TYPE, PHASE_SELECT_UNITS_PICK_TYPE):
            # Sacrifice wounded first, then footman, then ship, then knight, then siege
            prefs = (
                unit_action_off + 4,
                unit_action_off + 0,
                unit_action_off + 3,
                unit_action_off + 1,
                unit_action_off + 2,
            )
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase in (PHASE_MARCH_PICK_ORIGIN, PHASE_MUSTER_PICK_ORIGIN, PHASE_CP_PICK_REGION, PHASE_RAID_PICK_ORIGIN):
            pick = _pick_highest_value_region(
                reg, mask_row, me, p, dyn, region_off, num_regions, prefer_enemy=False, rng=rng
            )
            if pick is not None:
                chosen = pick

        elif phase == PHASE_RAVEN_MODE:
            chosen = _pick_first_legal(mask_row, (choice_off + 0, choice_off + 1, choice_off + 2), rng)

        elif phase == PHASE_SEE_TOP_WILDLING:
            wildling_str = float(glob[1]) * 12.0
            want_bottom = wildling_str >= 8.0 and own_pt < 3.0
            prefs = (choice_off + 1, choice_off + 0) if want_bottom else (choice_off + 0, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        if chosen < 0 or chosen >= mask_row.shape[0] or mask_row[chosen] == 0:
            # Sensible deterministic-with-tiebreak fallback for remaining phases
            # (RESOLVE_TIES, SIMPLE_CHOICE, SELECT_*, DISTRIBUTE_PT, etc.)
            reg_legal = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
            if len(reg_legal) > 0:
                pick = _pick_highest_value_region(
                    reg, mask_row, me, p, dyn, region_off, num_regions, prefer_enemy=False, rng=rng
                )
                chosen = pick if pick is not None else int(legal_all[0])
            else:
                # Avoid SKIP_OR_DONE when concrete actions exist in generic selection phases
                non_skip = legal_all[legal_all != skip_idx]
                if len(non_skip) > 0:
                    chosen = int(non_skip[int(rng.integers(len(non_skip)))])
                else:
                    chosen = int(legal_all[0])

        actions[b] = chosen

    # Final safety guarantee: every returned action is strictly legal
    invalid = np.flatnonzero(action_mask[np.arange(batch_size), actions] == 0)
    for b in invalid:
        legal = np.flatnonzero(action_mask[b] > 0)
        actions[b] = int(legal[int(rng.integers(len(legal)))])

    return actions
