from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from heuristic_bot import (
    NUM_BIDS,
    NUM_HOUSE_CARDS,
    NUM_MICRO_PHASES,
    NUM_ORDERS,
    PHASE_BID,
    PHASE_CHOOSE_HOUSE_CARD,
    PHASE_CP_CHOOSE_MODE,
    PHASE_CP_PICK_REGION,
    PHASE_DECLARE_SUPPORT,
    PHASE_DISTRIBUTE_PT,
    PHASE_MARCH_ASSIGN_UNIT,
    PHASE_MARCH_LEAVE_PT,
    PHASE_MARCH_PICK_ORIGIN,
    PHASE_MUSTER_ACTION,
    PHASE_MUSTER_PICK_ORIGIN,
    PHASE_PLACE_ORDER,
    PHASE_RAID_PICK_ORIGIN,
    PHASE_RAID_PICK_TARGET,
    PHASE_RAVEN_MODE,
    PHASE_RAVEN_PICK_ORDER,
    PHASE_RECONCILE_PICK_UNIT_TYPE,
    PHASE_RESOLVE_TIES,
    PHASE_SEE_TOP_WILDLING,
    PHASE_SELECT_UNITS_PICK_TYPE,
    PHASE_USE_VSB,
    _DEFENSE_ORDERS,
    _MARCH_ORDERS,
    _RAID_ORDERS,
    _SUPPORT_ORDERS,
    _pick_first_legal,
    _pick_highest_value_region,
)

# Canonical ASCII-sorted house card combat strengths per house from base-game data
_HOUSE_CARDS_BY_ID: dict[str, tuple[int, ...]] = {
    "baratheon": (2, 1, 0, 3, 1, 2, 4),
    "greyjoy": (0, 1, 2, 1, 4, 2, 3),
    "lannister": (0, 3, 2, 1, 2, 1, 4),
    "martell": (3, 1, 2, 0, 1, 2, 4),
    "stark": (0, 4, 2, 3, 2, 1, 1),
    "tyrell": (1, 4, 1, 0, 2, 2, 3),
}

_HOUSE_IDS_BY_PLAYER_COUNT: dict[int, tuple[str, ...]] = {
    3: ("baratheon", "lannister", "stark"),
    4: ("baratheon", "greyjoy", "lannister", "stark"),
    5: ("baratheon", "greyjoy", "lannister", "stark", "tyrell"),
    6: ("baratheon", "greyjoy", "lannister", "martell", "stark", "tyrell"),
}


@dataclass
class _BoardSignals:
    is_land: np.ndarray
    is_sea: np.ndarray
    is_port: np.ndarray
    castle_lvl: np.ndarray
    supply_icons: np.ndarray
    crown_icons: np.ndarray
    is_uncontrolled: np.ndarray
    is_mine: np.ndarray
    garrison: np.ndarray
    stand_foot: np.ndarray
    stand_knight: np.ndarray
    stand_siege: np.ndarray
    stand_ship: np.ndarray
    standing_units: np.ndarray
    total_units: np.ndarray
    def_str: np.ndarray
    atk_str_land: np.ndarray
    order_mod: np.ndarray
    has_own_order: np.ndarray
    is_march_placed: np.ndarray
    is_march_threatened: np.ndarray
    is_raid_threatened: np.ndarray
    pot_cp_pt: np.ndarray
    can_muster_cp_star: np.ndarray
    enemy_adj_str: np.ndarray


def _extract_board_signals(
    reg: np.ndarray,
    me: int,
    p: int,
    dyn: int,
    adjacency: Optional[np.ndarray],
) -> _BoardSignals:
    num_regions, feat_dim = reg.shape

    is_land = reg[:, 0] > 0.5
    is_sea = reg[:, 1] > 0.5
    is_port = reg[:, 2] > 0.5
    castle_lvl = reg[:, 3] * 2.0
    supply_icons = reg[:, 4] * 2.0
    crown_icons = reg[:, 5] * 2.0
    is_uncontrolled = reg[:, 6 + p] > 0.5
    is_mine = reg[:, 6 + p + 1 + me] > 0.5

    garrison = reg[:, dyn + 0] * 6.0
    stand_foot = reg[:, dyn + 2] * 4.0
    stand_knight = reg[:, dyn + 3] * 4.0
    stand_siege = reg[:, dyn + 4] * 2.0
    stand_ship = reg[:, dyn + 5] * 4.0
    wound_total = (
        reg[:, dyn + 6] * 4.0
        + reg[:, dyn + 7] * 4.0
        + reg[:, dyn + 8] * 2.0
        + reg[:, dyn + 9] * 4.0
    )

    standing_units = stand_foot + stand_knight + stand_siege + stand_ship
    total_units = standing_units + wound_total
    def_str = stand_foot + 2.0 * stand_knight + stand_ship + garrison
    atk_str_land = stand_foot + 2.0 * stand_knight + stand_ship
    order_mod = reg[:, dyn + 17] * 2.0
    is_march_placed = is_mine & (reg[:, dyn + 11] > 0.5)
    has_own_order = is_mine & (reg[:, dyn + 11 : dyn + 16].sum(axis=1) > 0.5)

    v2_reg_off = 2 * p + 29
    if feat_dim >= 2 * p + 34:
        is_march_threatened = reg[:, v2_reg_off + 0] > 0.5
        is_raid_threatened = reg[:, v2_reg_off + 1] > 0.5
        pot_cp_pt = reg[:, v2_reg_off + 2] * 3.0
        can_muster_cp_star = reg[:, v2_reg_off + 3] > 0.5
        enemy_adj_str = reg[:, v2_reg_off + 4] * 8.0
    else:
        is_march_threatened = np.zeros(num_regions, dtype=np.bool_)
        is_raid_threatened = np.zeros(num_regions, dtype=np.bool_)
        enemy_adj_str = np.zeros(num_regions, dtype=np.float32)

        if adjacency is not None and adjacency.shape[0] == num_regions:
            ctrl_block = reg[:, 6 + p + 1 : 6 + 2 * p + 1]
            ctrl_idx = np.where(ctrl_block.max(axis=1) > 0.5, ctrl_block.argmax(axis=1), -1)
            order_sum = reg[:, dyn + 10 : dyn + 16].sum(axis=1)
            can_march_or_hidden = (reg[:, dyn + 10] > 0.5) | (reg[:, dyn + 11] > 0.5) | (order_sum < 0.5)
            can_raid_or_hidden = (reg[:, dyn + 10] > 0.5) | (reg[:, dyn + 15] > 0.5) | (order_sum < 0.5)

            for r in range(num_regions):
                nbrs = np.flatnonzero(adjacency[r] > 0.0)
                for nb in nbrs:
                    if is_mine[nb] or total_units[nb] <= 0.5:
                        continue
                    if is_land[r]:
                        if is_land[nb]:
                            nb_str = (
                                stand_foot[nb]
                                + 2.0 * stand_knight[nb]
                                + (4.0 * stand_siege[nb] if castle_lvl[r] > 0.5 else 0.0)
                            )
                            enemy_adj_str[r] += nb_str
                            if can_march_or_hidden[nb]:
                                is_march_threatened[r] = True
                            if can_raid_or_hidden[nb]:
                                is_raid_threatened[r] = True
                        elif is_sea[nb]:
                            if can_raid_or_hidden[nb]:
                                is_raid_threatened[r] = True
                            sea_ctrl = int(ctrl_idx[nb])
                            if sea_ctrl >= 0 and sea_ctrl != me:
                                sea_nbrs = np.flatnonzero(adjacency[nb] > 0.0)
                                best_bridge = 0.0
                                for snb in sea_nbrs:
                                    if snb == r or not is_land[snb]:
                                        continue
                                    if int(ctrl_idx[snb]) == sea_ctrl and total_units[snb] > 0.5:
                                        snb_str = (
                                            stand_foot[snb]
                                            + 2.0 * stand_knight[snb]
                                            + (4.0 * stand_siege[snb] if castle_lvl[r] > 0.5 else 0.0)
                                        )
                                        if snb_str > best_bridge:
                                            best_bridge = float(snb_str)
                                        if can_march_or_hidden[snb]:
                                            is_march_threatened[r] = True
                                enemy_adj_str[r] += 0.75 * best_bridge
                    else:
                        if (is_sea[nb] or is_port[nb]) and total_units[nb] > 0.5:
                            enemy_adj_str[r] += stand_ship[nb]
                            if can_march_or_hidden[nb]:
                                is_march_threatened[r] = True
                            if can_raid_or_hidden[nb]:
                                is_raid_threatened[r] = True

        pot_cp_pt = np.where(is_land, 1.0 + crown_icons, np.where(is_port, 1.0, 0.0))
        can_muster_cp_star = is_mine & (castle_lvl > 0.5)

    return _BoardSignals(
        is_land=is_land,
        is_sea=is_sea,
        is_port=is_port,
        castle_lvl=castle_lvl,
        supply_icons=supply_icons,
        crown_icons=crown_icons,
        is_uncontrolled=is_uncontrolled,
        is_mine=is_mine,
        garrison=garrison,
        stand_foot=stand_foot,
        stand_knight=stand_knight,
        stand_siege=stand_siege,
        stand_ship=stand_ship,
        standing_units=standing_units,
        total_units=total_units,
        def_str=def_str,
        atk_str_land=atk_str_land,
        order_mod=order_mod,
        has_own_order=has_own_order,
        is_march_placed=is_march_placed,
        is_march_threatened=is_march_threatened,
        is_raid_threatened=is_raid_threatened,
        pot_cp_pt=pot_cp_pt,
        can_muster_cp_star=can_muster_cp_star,
        enemy_adj_str=enemy_adj_str,
    )


def _get_march_reachable_regions(
    focus_idx: int,
    sig: _BoardSignals,
    adjacency: Optional[np.ndarray],
) -> list[int]:
    """Return direct and friendly-sea-bridge reachable targets from focus_idx."""
    if adjacency is None or adjacency.shape[0] != len(sig.is_land):
        return []

    nbrs = np.flatnonzero(adjacency[focus_idx] > 0.0)
    if bool(sig.is_sea[focus_idx]) or bool(sig.is_port[focus_idx]):
        return [int(nb) for nb in nbrs if bool(sig.is_sea[nb]) or bool(sig.is_port[nb])]

    # Land region: direct land neighbors + 1-or-more friendly ship sea bridge
    targets: set[int] = set()
    sea_queue: list[int] = []
    seen_seas: set[int] = set()
    for nb in nbrs:
        nb_i = int(nb)
        if bool(sig.is_land[nb_i]):
            targets.add(nb_i)
        elif bool(sig.is_sea[nb_i]) and bool(sig.is_mine[nb_i]) and float(sig.total_units[nb_i]) >= 0.5:
            seen_seas.add(nb_i)
            sea_queue.append(nb_i)

    while sea_queue:
        s_idx = sea_queue.pop()
        for snb in np.flatnonzero(adjacency[s_idx] > 0.0):
            snb_i = int(snb)
            if snb_i == focus_idx:
                continue
            if bool(sig.is_land[snb_i]):
                targets.add(snb_i)
            elif (
                snb_i not in seen_seas
                and bool(sig.is_sea[snb_i])
                and bool(sig.is_mine[snb_i])
                and float(sig.total_units[snb_i]) >= 0.5
            ):
                seen_seas.add(snb_i)
                sea_queue.append(snb_i)

    return sorted(targets)


def _pick_place_order(
    reg: np.ndarray,
    sig: _BoardSignals,
    mask_row: np.ndarray,
    dyn: int,
    turn: float,
    own_supply: float,
    adjacency: Optional[np.ndarray],
    rng: np.random.Generator,
) -> int:
    focus_col = reg[:, dyn + 18]
    focus_idx = int(np.argmax(focus_col)) if float(focus_col.max()) > 0.5 else -1

    if focus_idx < 0:
        prefs = _MARCH_ORDERS + (11, 10, 9) + _DEFENSE_ORDERS + _SUPPORT_ORDERS + _RAID_ORDERS
        return _pick_first_legal(mask_row, prefs, rng)

    is_sea = bool(sig.is_sea[focus_idx])
    is_port = bool(sig.is_port[focus_idx])
    castle_lvl = float(sig.castle_lvl[focus_idx])
    supply_icons = float(sig.supply_icons[focus_idx])
    crown_icons = float(sig.crown_icons[focus_idx])
    standing_units = float(sig.standing_units[focus_idx])

    my_def_str = float(sig.def_str[focus_idx])
    my_atk_str = float(sig.atk_str_land[focus_idx] + 4.0 * sig.stand_siege[focus_idx])
    march_threat = bool(sig.is_march_threatened[focus_idx])
    raid_threat = bool(sig.is_raid_threatened[focus_idx])
    enemy_adj_str = float(sig.enemy_adj_str[focus_idx])
    threatened = march_threat or (enemy_adj_str > 0.5)

    max_army_size = 4.0 if own_supply >= 3.9 else (3.0 if own_supply >= 0.9 else 2.0)

    other_mine = sig.is_mine & (sig.total_units > 0.5) & (~sig.has_own_order)
    other_mine[focus_idx] = False
    other_safe = other_mine & (~sig.is_march_threatened) & (sig.enemy_adj_str <= 0.5)
    has_unplaced_safe_castle = bool((other_safe & (sig.castle_lvl > 0.5)).any())
    has_unplaced_safe_stronghold = bool((other_safe & (sig.castle_lvl >= 1.5)).any())
    other_atk = sig.atk_str_land + 4.0 * sig.stand_siege
    has_bigger_unplaced_army = bool((other_mine & (other_atk > my_atk_str + 0.5)).any())

    march_placed_count = int(sig.is_march_placed.sum())
    has_other_unplaced_land = bool((other_mine & sig.is_land).any())

    adj_own_threatened_castle = False
    adj_enemy_army = False
    adj_empty_sea = False
    if adjacency is not None and adjacency.shape[0] == reg.shape[0]:
        for nb in np.flatnonzero(adjacency[focus_idx] > 0.0):
            if bool(sig.is_mine[nb]) and float(sig.castle_lvl[nb]) > 0.5:
                if bool(sig.is_march_threatened[nb]) or float(sig.enemy_adj_str[nb]) > 0.5:
                    adj_own_threatened_castle = True
            if not bool(sig.is_mine[nb]) and float(sig.total_units[nb]) >= 1.0:
                adj_enemy_army = True
            if bool(sig.is_sea[nb]) and not bool(sig.is_mine[nb]) and float(sig.total_units[nb]) < 0.5:
                adj_empty_sea = True

    reach_unowned_castle = False
    reach_easy_castle = False
    reach_easy_supply = False
    reach_easy_land = False
    for tgt in _get_march_reachable_regions(focus_idx, sig, adjacency):
        if bool(sig.is_mine[tgt]):
            continue
        tgt_castle = float(sig.castle_lvl[tgt])
        tgt_supply = float(sig.supply_icons[tgt])
        tgt_def = float(
            sig.garrison[tgt]
            if sig.is_uncontrolled[tgt]
            else (sig.stand_foot[tgt] + 2.0 * sig.stand_knight[tgt] + sig.stand_ship[tgt] + sig.garrison[tgt])
        )
        effective_atk = my_atk_str if tgt_castle > 0.5 else float(sig.atk_str_land[focus_idx])
        if tgt_castle > 0.5:
            reach_unowned_castle = True
            if effective_atk >= tgt_def + 0.5:
                reach_easy_castle = True
        if bool(sig.is_land[tgt]) and effective_atk >= tgt_def + 0.5:
            reach_easy_land = True
            if tgt_supply > 0.5:
                reach_easy_supply = True

    march_prefs = (1, 0, 2) if has_bigger_unplaced_army else _MARCH_ORDERS
    cp_plain_first = (9, 10) if has_unplaced_safe_castle else (9, 10, 11)
    def_prefs = (4, 3, 5) if has_unplaced_safe_stronghold else _DEFENSE_ORDERS
    sup_prefs = (7, 6, 8) if has_unplaced_safe_stronghold else _SUPPORT_ORDERS
    cp_star_legal = mask_row[11] > 0

    if is_sea or is_port:
        if is_sea:
            if adj_own_threatened_castle:
                prefs = sup_prefs + _RAID_ORDERS + _MARCH_ORDERS + _DEFENSE_ORDERS + (9, 10, 11)
            elif standing_units >= 2.0 and (adj_empty_sea or reach_easy_castle):
                prefs = _MARCH_ORDERS + sup_prefs + _RAID_ORDERS + _DEFENSE_ORDERS + (9, 10, 11)
            else:
                prefs = sup_prefs + _RAID_ORDERS + _MARCH_ORDERS + _DEFENSE_ORDERS + (9, 10, 11)
        else:
            if adj_enemy_army or adj_own_threatened_castle:
                prefs = sup_prefs + _RAID_ORDERS + cp_plain_first + _MARCH_ORDERS + def_prefs
            else:
                prefs = sup_prefs + (9, 10) + _RAID_ORDERS + _MARCH_ORDERS + def_prefs + (11,)

    elif castle_lvl > 0.5 and threatened:
        # Hold threatened castles firmly with Defense +2/+1; counter-punch when stack has overwhelming force
        if (
            standing_units >= 3.0
            and my_def_str >= enemy_adj_str + 2.5
            and reach_easy_castle
        ) or (turn >= 9.5 and standing_units >= 2.0 and reach_easy_castle):
            prefs = march_prefs + def_prefs + sup_prefs + cp_plain_first + _RAID_ORDERS
        else:
            prefs = def_prefs + sup_prefs + cp_plain_first + march_prefs + _RAID_ORDERS

    elif castle_lvl > 0.5:
        # Safe backline castle:
        # 1) If stack is already built (>= 3 units or at supply army cap), march out to expand/reinforce front!
        # 2) If CP* is NOT legal and we have a viable mobile stack, march out instead of sitting idle with Def+1!
        # 3) Otherwise use CP* on our best stronghold/castle to build units.
        near_army_cap = standing_units >= max(2.5, max_army_size - 0.1)
        if near_army_cap and (reach_easy_castle or reach_easy_supply or reach_easy_land or standing_units >= 3.0):
            prefs = march_prefs + (11, 10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
        elif not cp_star_legal and standing_units >= 1.5 and (reach_easy_castle or reach_easy_supply or reach_easy_land):
            prefs = march_prefs + (10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
        elif castle_lvl < 1.5 and has_unplaced_safe_stronghold:
            if standing_units >= 1.5 and (reach_easy_castle or reach_easy_supply or reach_easy_land):
                prefs = march_prefs + (9, 10) + sup_prefs + def_prefs + (11,) + _RAID_ORDERS
            else:
                prefs = (9, 10) + march_prefs + sup_prefs + def_prefs + (11,) + _RAID_ORDERS
        elif turn <= 8.5 and cp_star_legal:
            if standing_units >= 2.5 and reach_easy_castle and march_placed_count == 0 and not has_other_unplaced_land:
                prefs = march_prefs + (11, 10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
            else:
                prefs = (11,) + march_prefs + (10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
        elif turn <= 8.5:
            # No CP* available here: expand if possible, else plain CP on high-crown or Support/March
            if standing_units >= 2.0:
                prefs = march_prefs + (10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
            elif crown_icons > 0.5:
                prefs = (10, 9) + sup_prefs + march_prefs + def_prefs + _RAID_ORDERS
            else:
                prefs = sup_prefs + march_prefs + (10, 9) + def_prefs + _RAID_ORDERS
        else:
            if reach_unowned_castle and standing_units >= 1.0:
                prefs = march_prefs + (11, 10, 9) + sup_prefs + def_prefs + _RAID_ORDERS
            else:
                prefs = def_prefs + (11, 10, 9) + sup_prefs + march_prefs + _RAID_ORDERS

    elif adj_own_threatened_castle:
        if standing_units >= 3.0 and reach_easy_castle and my_atk_str >= 4.0:
            prefs = march_prefs + sup_prefs + cp_plain_first + def_prefs + _RAID_ORDERS
        else:
            prefs = sup_prefs + march_prefs + cp_plain_first + def_prefs + _RAID_ORDERS

    elif reach_easy_castle or (own_supply < 3.5 and reach_easy_supply) or my_atk_str >= 2.5:
        prefs = march_prefs + sup_prefs + def_prefs + cp_plain_first + _RAID_ORDERS

    elif crown_icons > 0.5 and not raid_threat and not threatened:
        if turn >= 9.5 and reach_easy_castle and standing_units >= 1.0:
            prefs = march_prefs + (9, 10) + sup_prefs + def_prefs + _RAID_ORDERS
        else:
            prefs = (9, 10) + (
                (() if has_unplaced_safe_castle else (11,))
                + sup_prefs
                + march_prefs
                + def_prefs
                + _RAID_ORDERS
            )

    elif raid_threat or threatened:
        if crown_icons > 0.5 and raid_threat and not march_threat:
            prefs = def_prefs + _RAID_ORDERS + march_prefs + sup_prefs + cp_plain_first
        else:
            prefs = def_prefs + sup_prefs + march_prefs + _RAID_ORDERS + cp_plain_first

    elif march_placed_count == 0 and reach_easy_land and standing_units >= 1.0:
        prefs = march_prefs + cp_plain_first + sup_prefs + def_prefs + _RAID_ORDERS

    elif standing_units >= 1.0 and (crown_icons + supply_icons >= 0.5 or float(sig.pot_cp_pt[focus_idx]) >= 1.5):
        prefs = cp_plain_first + sup_prefs + march_prefs + def_prefs + _RAID_ORDERS

    else:
        prefs = sup_prefs + cp_plain_first + march_prefs + def_prefs + _RAID_ORDERS

    return _pick_first_legal(mask_row, prefs, rng)


def _pick_march_assign_unit(
    reg: np.ndarray,
    sig: _BoardSignals,
    mask_row: np.ndarray,
    dyn: int,
    region_off: int,
    num_regions: int,
    skip_idx: int,
    own_vp: float,
    own_supply: float,
    own_pt: float,
    rng: np.random.Generator,
) -> int:
    legal_regions = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
    if len(legal_regions) == 0:
        return _pick_first_legal(mask_row, (skip_idx,), rng)

    focus_col = reg[:, dyn + 18]
    focus_idx = int(np.argmax(focus_col)) if float(focus_col.max()) > 0.5 else -1
    staged_targets = np.flatnonzero(reg[:, dyn + 21] > 0.5)

    if focus_idx >= 0:
        focus_is_owned_castle = bool(sig.is_mine[focus_idx]) and float(sig.castle_lvl[focus_idx]) > 0.5
        focus_threatened = bool(sig.is_march_threatened[focus_idx]) or (float(sig.enemy_adj_str[focus_idx]) > 0.5)
        focus_total_units = float(sig.total_units[focus_idx])
        focus_order_mod = float(sig.order_mod[focus_idx])
        base_focus_atk = float(sig.atk_str_land[focus_idx]) + focus_order_mod
        focus_siege = float(sig.stand_siege[focus_idx])
    else:
        focus_is_owned_castle = False
        focus_threatened = False
        focus_total_units = 0.0
        base_focus_atk = 1.0
        focus_siege = 0.0

    max_army_size = 4.0 if own_supply >= 3.9 else (3.0 if own_supply >= 0.9 else 2.0)

    is_land_t = sig.is_land[legal_regions]
    is_sea_t = sig.is_sea[legal_regions]
    castle_t = sig.castle_lvl[legal_regions]
    supply_t = sig.supply_icons[legal_regions]
    crown_t = sig.crown_icons[legal_regions]
    is_uncontrolled_t = sig.is_uncontrolled[legal_regions]
    is_mine_t = sig.is_mine[legal_regions]
    is_staged_t = reg[legal_regions, dyn + 21] > 0.5

    garrison_t = sig.garrison[legal_regions]
    stand_str_t = (
        sig.stand_foot[legal_regions]
        + 2.0 * sig.stand_knight[legal_regions]
        + sig.stand_ship[legal_regions]
    )
    order_def_t = np.where(reg[legal_regions, dyn + 12] > 0.5, np.maximum(0.0, sig.order_mod[legal_regions]), 0.0)
    enemy_target_total = np.where(is_mine_t, 0.0, stand_str_t + garrison_t + order_def_t)

    my_focus_str_t = base_focus_atk + np.where(castle_t > 0.5, 4.0 * focus_siege, 0.0)
    favorable_attack = my_focus_str_t >= (enemy_target_total - 0.5)

    winning_7th_castle = bool(
        round(own_vp) >= 6
        and ((~is_mine_t) & (castle_t > 0.5) & favorable_attack).any()
    )

    # Never abandon a threatened owned castle empty (or any owned castle when out of PT or near enemies)
    # unless winning 7th castle immediately
    est_remaining_units = focus_total_units - float(len(staged_targets))
    must_hold_garrison = focus_is_owned_castle and (focus_threatened or own_pt < 0.9)
    if (
        must_hold_garrison
        and est_remaining_units <= 1.5
        and not winning_7th_castle
        and mask_row[skip_idx] > 0
    ):
        return skip_idx
    if focus_is_owned_castle and not focus_threatened and est_remaining_units <= 1.5:
        # Hold 1 garrison unit on safe home castles when all combat targets are already empty or non-castle
        has_attackable_castle = bool(((~is_mine_t) & (castle_t > 0.5) & favorable_attack & (enemy_target_total > 0.5)).any())
        if not has_attackable_castle and not winning_7th_castle and mask_row[skip_idx] > 0:
            # Keep 1 defender on owned castles instead of abandoning them completely
            if focus_total_units >= 1.9:
                return skip_idx

    not_mine = ~is_mine_t
    scores = np.zeros(len(legal_regions), dtype=np.float64)

    # Favorable unowned/enemy castles (+11 * castleLevel), neutral land (+3), suicidal penalty (-6 * enemy)
    scores += np.where(not_mine & (castle_t > 0.5) & favorable_attack, 11.0 * castle_t, 0.0)
    if round(own_vp) >= 6:
        scores += np.where(not_mine & (castle_t > 0.5) & favorable_attack, 25.0, 0.0)

    safe_neutral_land = is_uncontrolled_t & is_land_t & (enemy_target_total <= 0.5)
    scores += np.where(safe_neutral_land, 3.0, 0.0)
    if own_supply < 3.5:
        scores += np.where(not_mine & favorable_attack, 2.5 * supply_t, 0.0)
    scores += np.where(not_mine & (enemy_target_total <= 0.5) & is_sea_t, 2.0, 0.0)
    scores += np.where(not_mine & favorable_attack, 1.5 * (supply_t + crown_t), 0.0)
    scores += np.where(not_mine & (~is_uncontrolled_t) & favorable_attack & (castle_t <= 0.5), 1.0, 0.0)

    # Join an already-staged favorable combat target instead of sending a lone unit; prevent empty dogpiling
    scores += np.where(
        not_mine & is_staged_t & favorable_attack & (enemy_target_total > 0.5),
        4.0,
        0.0,
    )
    scores -= np.where(
        not_mine & is_staged_t & (enemy_target_total <= 0.5),
        12.0,
        0.0,
    )

    # Penalty against defended enemy stacks: mild friction if favorable, crushing penalty if suicidal
    has_enemy = not_mine & (enemy_target_total > 0.5)
    scores -= np.where(has_enemy & favorable_attack, 1.5 * enemy_target_total, 0.0)
    scores -= np.where(has_enemy & (~favorable_attack), 6.0 * enemy_target_total, 0.0)

    # Friendly redistribution: reinforce threatened own castle, or push surplus backline units toward frontier
    own_needs_reinforce = (
        is_mine_t
        & (castle_t > 0.5)
        & (sig.is_march_threatened[legal_regions] | (sig.enemy_adj_str[legal_regions] > 0.5))
        & (sig.def_str[legal_regions] < sig.enemy_adj_str[legal_regions] + 1.5)
        & (sig.total_units[legal_regions] < max_army_size - 0.1)
    )
    can_stage_forward = (
        focus_is_owned_castle
        and not focus_threatened
        and est_remaining_units >= 2.5
        and is_mine_t
        & (sig.total_units[legal_regions] < max_army_size - 0.1)
        & (~is_staged_t)
        & ((castle_t > 0.5) | (sig.enemy_adj_str[legal_regions] > 0.0))
    )
    if not (focus_is_owned_castle and focus_threatened):
        scores += np.where(own_needs_reinforce, 2.5, 0.0)
        scores += np.where(can_stage_forward & (~own_needs_reinforce), 1.0, 0.0)
        scores += np.where(is_mine_t & (~own_needs_reinforce) & (~can_stage_forward), -0.5 + 0.25 * castle_t, 0.0)
    else:
        scores += np.where(is_mine_t, -1.0, 0.0)

    scores += rng.uniform(0.0, 1e-3, size=len(legal_regions))

    best_pos = int(np.argmax(scores))
    best_score = float(scores[best_pos])
    best_region_act = region_off + int(legal_regions[best_pos])

    if mask_row[skip_idx] > 0 and best_score < 0.0:
        return skip_idx
    return best_region_act


def _pick_muster_action(
    reg: np.ndarray,
    sig: _BoardSignals,
    mask_row: np.ndarray,
    dyn: int,
    turn: float,
    region_off: int,
    num_regions: int,
    unit_action_off: int,
    skip_idx: int,
    rng: np.random.Generator,
) -> int:
    focus_col = reg[:, dyn + 18]
    focus_idx = int(np.argmax(focus_col)) if float(focus_col.max()) > 0.5 else -1

    focus_threatened = False
    focus_def_str = 0.0
    if focus_idx >= 0:
        focus_threatened = bool(sig.is_march_threatened[focus_idx]) or (float(sig.enemy_adj_str[focus_idx]) > 0.5)
        focus_def_str = float(sig.def_str[focus_idx])

    legal_ship_idxs = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
    if len(legal_ship_idxs) > 1:
        ship_scores = (
            np.where(sig.is_sea[legal_ship_idxs], 2.0, 0.5)
            - 1.5 * sig.enemy_adj_str[legal_ship_idxs]
            - 0.3 * sig.total_units[legal_ship_idxs]
            + rng.uniform(0.0, 1e-3, size=len(legal_ship_idxs))
        )
        ordered = legal_ship_idxs[np.argsort(-ship_scores)]
        legal_ship_regions = [region_off + int(r) for r in ordered]
    else:
        legal_ship_regions = [region_off + int(r) for r in legal_ship_idxs]

    # Siege engines have 0 defense strength; prioritize them from Turn 3+ when castle has defenders
    if turn >= 3.0 and (not focus_threatened or focus_def_str >= 2.0):
        recruit_prefs = [
            unit_action_off + 1,  # KNIGHT
            unit_action_off + 3,  # UPGRADE_KNIGHT
            unit_action_off + 2,  # SIEGE
            unit_action_off + 0,  # FOOTMAN
            *legal_ship_regions,  # SHIP into adjacent sea/port
            unit_action_off + 4,  # UPGRADE_SIEGE
        ]
    else:
        recruit_prefs = [
            unit_action_off + 1,  # KNIGHT
            unit_action_off + 3,  # UPGRADE_KNIGHT
            unit_action_off + 0,  # FOOTMAN
            *legal_ship_regions,  # SHIP into adjacent sea/port
            unit_action_off + 2,  # SIEGE
            unit_action_off + 4,  # UPGRADE_SIEGE
        ]
    return _pick_first_legal(mask_row, recruit_prefs + [skip_idx], rng)


def _pick_bid(
    glob: np.ndarray,
    mask_row: np.ndarray,
    p: int,
    own_pt: float,
    bid_off: int,
    rng: np.random.Generator,
) -> int:
    legal_bids = np.flatnonzero(mask_row[bid_off : bid_off + NUM_BIDS] > 0)
    if len(legal_bids) == 0:
        legal_all = np.flatnonzero(mask_row > 0)
        return int(legal_all[0])

    if own_pt <= 0.5:
        target_bid = 0
    else:
        bid_ctx_off = 38 + p
        is_iron_throne = float(glob[bid_ctx_off + 0]) > 0.5
        is_fiefdoms = float(glob[bid_ctx_off + 1]) > 0.5
        is_kings_court = float(glob[bid_ctx_off + 2]) > 0.5
        is_wildlings = float(glob[bid_ctx_off + 3]) > 0.5
        wildling_str = float(glob[1]) * 12.0

        if is_kings_court:
            frac = float(rng.uniform(0.40, 0.55))
            target_bid = min(6, max(1 if own_pt >= 1.5 else 0, int(round(own_pt * frac))))
        elif is_wildlings:
            if wildling_str >= 8.0:
                frac = float(rng.uniform(0.30, 0.45))
                target_bid = min(8, max(1 if own_pt >= 1.5 else 0, int(round(own_pt * frac))))
            elif wildling_str >= 4.0:
                frac = float(rng.uniform(0.15, 0.25))
                target_bid = min(4, max(1 if own_pt >= 3.0 else 0, int(round(own_pt * frac))))
            else:
                target_bid = 1 if own_pt >= 4.0 else 0
        elif is_iron_throne or is_fiefdoms:
            frac = float(rng.uniform(0.25, 0.35))
            target_bid = min(5, max(1 if own_pt >= 2.0 else 0, int(round(own_pt * frac))))
        else:
            frac = float(rng.uniform(0.25, 0.35))
            target_bid = min(5, max(1 if own_pt >= 2.0 else 0, int(round(own_pt * frac))))

    best_bid_pos = int(np.argmin(np.abs(legal_bids - target_bid)))
    return bid_off + int(legal_bids[best_bid_pos])


def _pick_house_card(
    reg: np.ndarray,
    glob: np.ndarray,
    mask_row: np.ndarray,
    me: int,
    p: int,
    dyn: int,
    combat_off: int,
    house_card_off: int,
    is_combat: bool,
    atk_base: float,
    def_base: float,
) -> int:
    legal_cards = np.flatnonzero(mask_row[house_card_off : house_card_off + NUM_HOUSE_CARDS] > 0)
    if len(legal_cards) == 0:
        legal_all = np.flatnonzero(mask_row > 0)
        return int(legal_all[0])

    house_ids = _HOUSE_IDS_BY_PLAYER_COUNT.get(p)
    if house_ids is not None and 0 <= me < len(house_ids):
        strengths = _HOUSE_CARDS_BY_ID[house_ids[me]]
        sorted_cards = sorted(
            (int(c) for c in legal_cards),
            key=lambda c: (strengths[c] if c < len(strengths) else c, c),
        )
    else:
        sorted_cards = [int(c) for c in legal_cards]

    if not is_combat or len(sorted_cards) == 1:
        return house_card_off + sorted_cards[0]

    atk_is_me = float(glob[combat_off + 1 + me]) > 0.5
    def_is_me = float(glob[combat_off + 1 + p + me]) > 0.5
    my_base = atk_base if atk_is_me else def_base
    opp_base = def_base if atk_is_me else atk_base
    diff = my_base - opp_base

    def_col = reg[:, dyn + 20]
    def_idx = int(np.argmax(def_col)) if float(def_col.max()) > 0.5 else -1
    is_castle_battle = def_idx >= 0 and float(reg[def_idx, 3]) * 2.0 > 0.5
    is_castle_defense = def_is_me and is_castle_battle

    # Save top cards in trivial wins or hopeless losses; deploy strongest in close / castle fights
    if diff >= 4.5 or (diff <= -4.5 and not is_castle_defense):
        chosen_slot = sorted_cards[0]
    elif is_castle_defense and -3.5 <= diff <= 3.5:
        chosen_slot = sorted_cards[-1]
    elif abs(diff) <= 2.5 or (is_castle_battle and -2.5 <= diff <= 3.0):
        chosen_slot = sorted_cards[-1]
    else:
        chosen_slot = sorted_cards[len(sorted_cards) // 2]

    return house_card_off + chosen_slot


def select_macro_defense_actions(
    region_obs: np.ndarray,
    global_obs: np.ndarray,
    action_mask: np.ndarray,
    current_player: np.ndarray,
    player_count: int,
    rng: np.random.Generator,
    adjacency: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Macro-Economy + Fortified Defense + Counter-Punch Bot for Swords & Ravens.

    Supports both encoder v1 (2*P + 29 region dims) and encoder v2 (2*P + 34 region dims),
    using v2 threat features directly when present or computing direct/2-hop neighbor
    threats from `adjacency` + `region_obs` when running on v1.
    Always returns legal actions satisfying action_mask[i, actions[i]] == 1.
    """
    batch_size, num_regions, _ = region_obs.shape
    p = int(player_count)

    # Region feature offset for dynamic block after static + home/controller one-hots
    dyn = 7 + 2 * p

    # Global feature offsets from ai-training/stateEncoder.ts (identical prefix in v1 and v2)
    phase_off = 3 + p
    combat_off = 42 + p
    house_stats_off = 47 + 3 * p

    # Action offsets from ai-training/actionSpace.ts
    region_off = NUM_ORDERS
    house_card_off = region_off + num_regions
    bid_off = house_card_off + NUM_HOUSE_CARDS
    choice_off = bid_off + NUM_BIDS
    unit_action_off = choice_off + 6  # NUM_CHOICES = 6
    skip_idx = unit_action_off + 5    # NUM_UNIT_ACTIONS = 5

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
        own_vp = float(glob[house_stats_off + me * 16 + 0]) * 7.0
        own_supply = float(glob[house_stats_off + me * 16 + 2]) * 6.0
        own_pt = float(glob[house_stats_off + me * 16 + 3]) * 20.0

        is_combat = float(glob[combat_off]) > 0.5
        atk_base = float(glob[combat_off + 1 + 2 * p]) * 15.0
        def_base = float(glob[combat_off + 2 + 2 * p]) * 15.0
        atk_card = float(glob[combat_off + 3 + 2 * p]) * 5.0
        def_card = float(glob[combat_off + 4 + 2 * p]) * 5.0

        sig = _extract_board_signals(reg, me, p, dyn, adjacency)
        chosen = -1

        if phase in (PHASE_PLACE_ORDER, PHASE_RAVEN_PICK_ORDER):
            chosen = _pick_place_order(reg, sig, mask_row, dyn, turn, own_supply, adjacency, rng)

        elif phase == PHASE_CP_CHOOSE_MODE:
            if turn <= 9.2:
                chosen = _pick_first_legal(mask_row, (choice_off + 1, choice_off + 0), rng)
            else:
                chosen = _pick_first_legal(mask_row, (choice_off + 0, choice_off + 1), rng)

        elif phase == PHASE_MUSTER_ACTION:
            chosen = _pick_muster_action(
                reg, sig, mask_row, dyn, turn, region_off, num_regions, unit_action_off, skip_idx, rng
            )

        elif phase == PHASE_MARCH_ASSIGN_UNIT:
            chosen = _pick_march_assign_unit(
                reg, sig, mask_row, dyn, region_off, num_regions, skip_idx, own_vp, own_supply, own_pt, rng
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
            want_yes = (has_value and own_pt >= 1.0) or (own_pt >= 4.0)
            prefs = (choice_off + 1, choice_off + 0) if want_yes else (choice_off + 0, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase == PHASE_BID:
            chosen = _pick_bid(glob, mask_row, p, own_pt, bid_off, rng)

        elif phase == PHASE_CHOOSE_HOUSE_CARD:
            chosen = _pick_house_card(
                reg, glob, mask_row, me, p, dyn, combat_off, house_card_off, is_combat, atk_base, def_base
            )

        elif phase == PHASE_USE_VSB:
            atk_is_me = float(glob[combat_off + 1 + me]) > 0.5
            atk_total = atk_base + atk_card
            def_total = def_base + def_card
            my_total = atk_total if atk_is_me else def_total
            opp_total = def_total if atk_is_me else atk_total
            want_vsb = is_combat and (abs(my_total - opp_total) <= 2.1)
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
                atk_slice = glob[combat_off + 1 : combat_off + 1 + p]
                def_slice = glob[combat_off + 1 + p : combat_off + 1 + 2 * p]
                atk_h = int(np.argmax(atk_slice))
                def_h = int(np.argmax(def_slice))
                atk_vp = float(glob[house_stats_off + atk_h * 16 + 0]) * 7.0
                def_vp = float(glob[house_stats_off + def_h * 16 + 0]) * 7.0
                if atk_vp >= 4.0 and atk_vp > def_vp:
                    prefs = (choice_off + 2, choice_off + 0, choice_off + 1)
                elif def_vp >= 5.0 and def_vp > atk_vp:
                    prefs = (choice_off + 1, choice_off + 0, choice_off + 2)
                else:
                    prefs = (choice_off + 0, choice_off + 2, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase in (PHASE_RECONCILE_PICK_UNIT_TYPE, PHASE_SELECT_UNITS_PICK_TYPE):
            prefs = (
                unit_action_off + 4,
                unit_action_off + 0,
                unit_action_off + 3,
                unit_action_off + 1,
                unit_action_off + 2,
            )
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase == PHASE_MUSTER_PICK_ORIGIN:
            legal_castles = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
            if len(legal_castles) > 0:
                m_scores = (
                    4.0 * sig.castle_lvl[legal_castles]
                    + 2.0 * np.where(sig.is_march_threatened[legal_castles] | (sig.enemy_adj_str[legal_castles] > 0.5), 1.0, 0.0)
                    + rng.uniform(0.0, 1e-3, size=len(legal_castles))
                )
                chosen = region_off + int(legal_castles[int(np.argmax(m_scores))])

        elif phase in (PHASE_MARCH_PICK_ORIGIN, PHASE_CP_PICK_REGION, PHASE_RAID_PICK_ORIGIN):
            pick = _pick_highest_value_region(
                reg, mask_row, me, p, dyn, region_off, num_regions, prefer_enemy=False, rng=rng
            )
            if pick is not None:
                chosen = pick

        elif phase == PHASE_RAVEN_MODE:
            chosen = _pick_first_legal(mask_row, (choice_off + 1, choice_off + 0, choice_off + 2), rng)

        elif phase == PHASE_SEE_TOP_WILDLING:
            wildling_str = float(glob[1]) * 12.0
            want_bottom = wildling_str >= 8.0 and own_pt < 3.0
            prefs = (choice_off + 1, choice_off + 0) if want_bottom else (choice_off + 0, choice_off + 1)
            chosen = _pick_first_legal(mask_row, prefs, rng)

        elif phase in (PHASE_RESOLVE_TIES, PHASE_DISTRIBUTE_PT):
            if phase == PHASE_RESOLVE_TIES and mask_row[choice_off + me] > 0:
                chosen = choice_off + me
            else:
                vps = [
                    (float(glob[house_stats_off + h * 16 + 0]) * 7.0, h)
                    for h in range(p)
                    if mask_row[choice_off + h] > 0
                ]
                if vps:
                    vps.sort()
                    chosen = choice_off + vps[0][1]

        if chosen < 0 or chosen >= mask_row.shape[0] or mask_row[chosen] == 0:
            reg_legal = np.flatnonzero(mask_row[region_off : region_off + num_regions] > 0)
            if len(reg_legal) > 0:
                pick = _pick_highest_value_region(
                    reg, mask_row, me, p, dyn, region_off, num_regions, prefer_enemy=False, rng=rng
                )
                chosen = pick if pick is not None else int(legal_all[0])
            else:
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
