from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional

_THIS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _THIS_DIR.parents[1]

_MARCH_TYPES = frozenset({"march-minus-one", "march", "march-plus-one", "sea-march"})
_DEFENSE_TYPES = frozenset(
    {"defense-plus-one", "defense-plus-two", "defense-plus-three", "defense-plus-one-muster"}
)
_SUPPORT_TYPES = frozenset({"support", "support-plus-one", "sea-support"})
_PLAIN_CP_TYPES = frozenset({"consolidate-power", "sea-iron-bank"})
_STAR_CP_TYPES = frozenset({"special-consolidate-power"})
_RAID_TYPES = frozenset({"raid", "special-raid", "raid-support-plus-one"})

_BASE_RAIDABLE_TYPES = (
    _RAID_TYPES | _PLAIN_CP_TYPES | _STAR_CP_TYPES | _SUPPORT_TYPES
)
_STAR_RAIDABLE_TYPES = _BASE_RAIDABLE_TYPES | _DEFENSE_TYPES

# Order ID -> type string from src/common/ingame-game-state/game-data-structure/orders.ts
_ORDER_ID_TO_TYPE: dict[int, str] = {
    1: "march-minus-one",
    2: "march",
    3: "march-plus-one",
    4: "defense-plus-one",
    5: "defense-plus-one",
    6: "defense-plus-two",
    7: "support",
    8: "support",
    9: "support-plus-one",
    10: "consolidate-power",
    11: "consolidate-power",
    12: "special-consolidate-power",
    13: "raid",
    14: "raid",
    15: "special-raid",
    16: "march",
    17: "raid-support-plus-one",
    18: "defense-plus-one-muster",
    19: "defense-plus-three",
    20: "sea-march",
    21: "sea-support",
    22: "sea-iron-bank",
}

_CKPT_PREFIX_RE = re.compile(r"^\d+p_4070ti_")


@dataclass(frozen=True)
class RegionStatic:
    id: str
    region_type: str  # "land" | "sea" | "port"
    castle_level: int
    crown_icons: int
    supply_icons: int
    super_controller: Optional[str]


@dataclass
class MapTopology:
    regions: dict[str, RegionStatic]
    neighbors: dict[str, set[str]]
    port_land: dict[str, str]
    port_sea: dict[str, str]
    blocked_by_player_count: dict[int, set[str]]
    house_card_strengths: dict[str, dict[str, int]]

    def is_raid_edge_allowed(self, src_id: str, dst_id: str) -> bool:
        src_type = self.regions[src_id].region_type
        dst_type = self.regions[dst_id].region_type
        if src_type == "land":
            return dst_type == "land"
        if src_type == "sea":
            return dst_type in ("sea", "land", "port")
        if src_type == "port":
            return dst_type == "sea"
        return False


def load_static_topology(server_dir: Path = _SERVER_DIR) -> MapTopology:
    """Load exact static map regions, borders, playerCount blocks, and house card strengths."""
    westeros_path = server_dir / "data" / "westeros.json"
    base_data_path = server_dir / "data" / "baseGameData.json"

    westeros = json.loads(westeros_path.read_text(encoding="utf-8"))
    base_data = json.loads(base_data_path.read_text(encoding="utf-8"))

    layers = {layer["name"]: layer for layer in westeros.get("layers", [])}
    reg_layer = layers["Regions"]
    brd_layer = layers["Borders"]

    regions: dict[str, RegionStatic] = {}
    for obj in reg_layer.get("objects", []):
        props = {p["name"]: p["value"] for p in obj.get("properties", [])}
        rid = str(props["id"])
        regions[rid] = RegionStatic(
            id=rid,
            region_type=str(props["type"]),
            castle_level=int(props.get("castleLevel", 0)),
            crown_icons=int(props.get("crownIcons", 0)),
            supply_icons=int(props.get("supplyIcons", 0)),
            super_controller=(
                str(props["superController"])
                if props.get("superController") is not None
                else None
            ),
        )

    neighbors: dict[str, set[str]] = {rid: set() for rid in regions}
    for obj in brd_layer.get("objects", []):
        props = {p["name"]: p["value"] for p in obj.get("properties", [])}
        src = props.get("from")
        dst = props.get("to")
        if src in regions and dst in regions:
            neighbors[src].add(dst)
            neighbors[dst].add(src)

    port_land: dict[str, str] = {}
    port_sea: dict[str, str] = {}
    for rid, rinfo in regions.items():
        if rinfo.region_type == "port":
            for nb in neighbors[rid]:
                nb_type = regions[nb].region_type
                if nb_type == "land":
                    port_land[rid] = nb
                elif nb_type == "sea":
                    port_sea[rid] = nb

    blocked_by_p: dict[int, set[str]] = {}
    base_setup = (base_data.get("setups") or {}).get("base-game") or {}
    for psetup in base_setup.get("playerSetups", []):
        pc = int(psetup["playerCount"])
        blocked_by_p[pc] = {str(r) for r in psetup.get("blockedRegions", [])}

    house_card_strengths: dict[str, dict[str, int]] = {}
    for hid, hdata in (base_data.get("houses") or {}).items():
        cards: dict[str, int] = {}
        for cid, cdata in (hdata.get("houseCards") or {}).items():
            cards[str(cid)] = int(cdata.get("combatStrength", 0))
        house_card_strengths[str(hid)] = cards

    return MapTopology(
        regions=regions,
        neighbors=neighbors,
        port_land=port_land,
        port_sea=port_sea,
        blocked_by_player_count=blocked_by_p,
        house_card_strengths=house_card_strengths,
    )


@dataclass
class ModelStats:
    label: str
    seats: int = 0
    wins: int = 0
    instant_7c_wins: int = 0
    house_rounds: int = 0

    # 1. Raids
    total_raids: int = 0
    useless_raids: int = 0
    raid_no_adj_enemy_unit: int = 0

    # 2. Order Mix
    total_orders: int = 0
    march_orders: int = 0
    def_orders: int = 0
    sup_orders: int = 0
    plain_cp_orders: int = 0
    star_cp_orders: int = 0
    raid_orders: int = 0

    # 3. CP* Mustering
    cp_star_on_castle: int = 0
    cp_star_mustered: int = 0
    cp_star_castle_pt_only: int = 0

    # 4. Crown PT Efficiency
    cp_pt_gained: int = 0
    plain_cp_crown_or_port: int = 0

    # 5. Empty Castle Abandonment
    castle_vacate_choices: int = 0
    abandoned_castle_count: int = 0

    # 6. Combat
    atk_combats: int = 0
    atk_wins: int = 0
    suicidal_atks: int = 0

    # 7. Bidding Discipline
    bids_sum: int = 0
    bids_count: int = 0
    wildling_rich_opps: int = 0
    wildling_rich_zero_bids: int = 0


def _pct(num: float, den: float) -> float:
    return (100.0 * num / den) if den > 0 else 0.0


def _shorten_ckpt(ckpt_raw: str) -> str:
    clean = ckpt_raw.strip()
    if clean.endswith(".pt"):
        clean = clean[:-3]
    clean = _CKPT_PREFIX_RE.sub("", clean)
    return clean


def resolve_seat_group_label(
    raw_ctrl: str,
    meta: Optional[dict[str, Any]],
    group_by: str,
) -> str:
    if group_by == "raw":
        return raw_ctrl
    if group_by == "category":
        cat = str((meta or {}).get("category") or "unknown")
        return f"{cat}:{raw_ctrl}"

    # group_by == "model"
    s = raw_ctrl.strip()
    low = s.lower()
    if low == "macro_defense":
        return "MacroDefenseBot"
    if low == "heuristic":
        return "HeuristicBot"
    if low == "random":
        return "RandomBot"

    m_la = re.match(r"^lookahead(?:-k\d+h\d+)?\s+\((.+)\)$", s)
    if m_la:
        ckpt_tag = _shorten_ckpt(m_la.group(1))
        base = ckpt_tag.split("/")[0] if ckpt_tag.endswith("/latest") else ckpt_tag
        return f"{base}+Lookahead"

    m_mcts = re.match(r"^mcts-(\d+)\s+\((.+)\)$", s)
    if m_mcts:
        sims = m_mcts.group(1)
        ckpt_tag = _shorten_ckpt(m_mcts.group(2))
        base = ckpt_tag.split("/")[0] if ckpt_tag.endswith("/latest") else ckpt_tag
        return f"{base}+MCTS({sims})"

    m_rl = re.match(r"^rl\s+\((.+)\)$", s)
    if m_rl:
        return _shorten_ckpt(m_rl.group(1))

    return s


def _compute_world_controllers(
    world_state: list[dict[str, Any]],
    topo: MapTopology,
    active_houses: set[str],
    blocked_regions: set[str],
) -> tuple[dict[str, Optional[str]], dict[str, Optional[str]], dict[str, Optional[str]]]:
    """
    Reconstruct exact Region.getController(), unit-owner, and order map from an
    `orders-revealed.worldState` snapshot.
    """
    ctrl: dict[str, Optional[str]] = {}
    unit_owner: dict[str, Optional[str]] = {}
    order_map: dict[str, Optional[str]] = {}

    by_id = {str(r["id"]): r for r in world_state}

    # Pass 1: land and sea regions
    for rid, rstatic in topo.regions.items():
        if rid in blocked_regions:
            continue
        snap = by_id.get(rid, {})
        units = snap.get("units") or []
        if units:
            owner = str(units[0]["house"])
            unit_owner[rid] = owner
            if rstatic.region_type != "port":
                ctrl[rid] = owner
        else:
            unit_owner[rid] = None

        if "order" in snap and snap["order"] is not None:
            order_map[rid] = str(snap["order"]["type"])
        else:
            order_map[rid] = None

        if rstatic.region_type != "port" and rid not in ctrl:
            cpt = snap.get("controlPowerToken")
            if cpt:
                ctrl[rid] = str(cpt)
            else:
                over = snap.get("overwrittenSuperControlPowerToken")
                sup = str(over) if over else rstatic.super_controller
                ctrl[rid] = sup if sup in active_houses else None

    # Pass 2: port regions (if no units, inherit controller from adjacent land castle)
    for rid, rstatic in topo.regions.items():
        if rid in blocked_regions or rstatic.region_type != "port":
            continue
        if unit_owner.get(rid) is not None:
            ctrl[rid] = unit_owner[rid]
        else:
            land_nb = topo.port_land.get(rid)
            ctrl[rid] = ctrl.get(land_nb) if land_nb else None

    return ctrl, unit_owner, order_map


def audit_match_dir(
    match_dir: Path,
    topo: MapTopology,
    stats_by_label: dict[str, ModelStats],
    group_by: str = "model",
) -> None:
    game_path = match_dir / "local-entire-game.json"
    meta_path = match_dir / "meta.json"
    if not game_path.is_file():
        return

    game_json = json.loads(game_path.read_text(encoding="utf-8"))
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    ingame = game_json.get("childGameState") or {}
    if ingame.get("type") != "ingame":
        return

    game_obj = ingame.get("game") or {}
    houses_raw = game_obj.get("houses") or []
    if isinstance(houses_raw, list):
        active_houses = [str(h["id"]) for h in houses_raw]
    elif isinstance(houses_raw, dict):
        active_houses = [str(k) for k in houses_raw.keys()]
    else:
        return
    active_house_set = set(active_houses)
    player_count = int(meta_json.get("playerCount") or len(active_houses))
    blocked_regions = topo.blocked_by_player_count.get(player_count, set())

    seat_ctrls = meta_json.get("seatControllers") or {}
    ckpt_fallback = str(meta_json.get("checkpoint") or "unknown")
    house_to_label: dict[str, str] = {}
    for hid in active_houses:
        raw_ctrl = str(seat_ctrls.get(hid) or f"rl ({ckpt_fallback})")
        label = resolve_seat_group_label(raw_ctrl, meta_json, group_by=group_by)
        house_to_label[hid] = label
        if label not in stats_by_label:
            stats_by_label[label] = ModelStats(label=label)
        stats_by_label[label].seats += 1

    winner_hid = meta_json.get("winner")
    if isinstance(winner_hid, dict):
        winner_hid = winner_hid.get("id")
    win_type = str(meta_json.get("winType") or "")
    if not winner_hid and (ingame.get("childGameState") or {}).get("type") == "game-ended":
        raw_w = (ingame.get("childGameState") or {}).get("winner")
        winner_hid = raw_w.get("id") if isinstance(raw_w, dict) else raw_w
    if winner_hid in house_to_label:
        st_win = stats_by_label[house_to_label[winner_hid]]
        st_win.wins += 1
        if "7_castle" in win_type or (int(meta_json.get("rounds") or game_obj.get("turn") or 10) < 10 and win_type != "round_10_tiebreaker"):
            st_win.instant_7c_wins += 1

    logs = (ingame.get("gameLogManager") or {}).get("logs") or []

    # Per-match state tracking for accurate round/PT/raid/CP* attribution
    pt_tracker: dict[str, int] = {hid: 5 for hid in active_houses}
    in_cp_resolution = False
    current_round_orders: dict[str, Optional[str]] = {}
    current_round_ctrls: dict[str, Optional[str]] = {}
    current_round_unit_owners: dict[str, Optional[str]] = {}
    revealed_raid_regions: list[tuple[str, str, str]] = []  # (house, region_id, order_type)
    revealed_cp_star_castles_this_round: dict[str, set[str]] = defaultdict(set)

    def _flush_pending_raids() -> None:
        nonlocal revealed_raid_regions
        if not revealed_raid_regions:
            return
        for h, rid, ot in revealed_raid_regions:
            st = stats_by_label.get(house_to_label.get(h, ""))
            if st is None:
                continue
            raidable_set = _STAR_RAIDABLE_TYPES if ot == "special-raid" else _BASE_RAIDABLE_TYPES
            has_raidable_target = False
            has_adj_enemy_unit = False
            for nb in topo.neighbors.get(rid, ()):
                if nb in blocked_regions:
                    continue
                if not topo.is_raid_edge_allowed(rid, nb):
                    continue
                nb_unit_owner = current_round_unit_owners.get(nb)
                if nb_unit_owner is not None and nb_unit_owner != h:
                    has_adj_enemy_unit = True
                nb_ctrl = current_round_ctrls.get(nb)
                nb_ord = current_round_orders.get(nb)
                if nb_ctrl is not None and nb_ctrl != h and nb_ord in raidable_set:
                    has_raidable_target = True
            st.total_raids += 1
            if not has_raidable_target:
                st.useless_raids += 1
            if not has_adj_enemy_unit:
                st.raid_no_adj_enemy_unit += 1
        revealed_raid_regions = []

    for item in logs:
        d = item.get("data") or {}
        t = d.get("type")

        if t == "orders-revealed":
            if d.get("onlySnapshot"):
                continue
            in_cp_resolution = False
            revealed_cp_star_castles_this_round.clear()

            gs = d.get("gameSnapshot") or {}
            for hsnap in gs.get("housesOnVictoryTrack") or []:
                hid = str(hsnap["id"])
                if hid in pt_tracker and "powerTokens" in hsnap:
                    pt_tracker[hid] = int(hsnap["powerTokens"])

            world_state = d.get("worldState") or []
            current_round_ctrls, current_round_unit_owners, current_round_orders = _compute_world_controllers(
                world_state, topo, active_house_set, blocked_regions
            )

            # Every active house gets +1 house_round on each Planning -> Action reveal
            for hid in active_houses:
                stats_by_label[house_to_label[hid]].house_rounds += 1

            revealed_raid_regions = []
            for rid, ot in current_round_orders.items():
                if ot is None:
                    continue
                owner = current_round_ctrls.get(rid)
                if owner not in house_to_label:
                    continue
                st = stats_by_label[house_to_label[owner]]
                rstatic = topo.regions.get(rid)

                st.total_orders += 1
                if ot in _MARCH_TYPES:
                    st.march_orders += 1
                elif ot in _DEFENSE_TYPES:
                    st.def_orders += 1
                elif ot in _SUPPORT_TYPES:
                    st.sup_orders += 1
                elif ot in _PLAIN_CP_TYPES:
                    st.plain_cp_orders += 1
                    if rstatic is not None and (rstatic.crown_icons > 0 or rstatic.region_type == "port"):
                        st.plain_cp_crown_or_port += 1
                elif ot in _STAR_CP_TYPES:
                    st.star_cp_orders += 1
                    if rstatic is not None and rstatic.castle_level > 0:
                        st.cp_star_on_castle += 1
                        revealed_cp_star_castles_this_round[owner].add(rid)
                elif ot in _RAID_TYPES:
                    st.raid_orders += 1
                    revealed_raid_regions.append((owner, rid, ot))

        elif t == "raven-holder-replace-order":
            # Keep revealed order map + order mix + CP*/Raid accounting exact if Raven swapped an order
            h = str(d.get("ravenHolder", ""))
            rid = str(d.get("region", ""))
            orig_ot = _ORDER_ID_TO_TYPE.get(int(d.get("originalOrder", -1)))
            new_ot = _ORDER_ID_TO_TYPE.get(int(d.get("newOrder", -1)))
            if h in house_to_label and rid in current_round_orders and new_ot is not None:
                st = stats_by_label[house_to_label[h]]
                rstatic = topo.regions.get(rid)
                current_round_orders[rid] = new_ot
                if orig_ot in _RAID_TYPES:
                    st.raid_orders = max(0, st.raid_orders - 1)
                    revealed_raid_regions = [x for x in revealed_raid_regions if x[1] != rid]
                elif orig_ot in _STAR_CP_TYPES:
                    st.star_cp_orders = max(0, st.star_cp_orders - 1)
                    if rstatic is not None and rstatic.castle_level > 0:
                        st.cp_star_on_castle = max(0, st.cp_star_on_castle - 1)
                        revealed_cp_star_castles_this_round[h].discard(rid)
                elif orig_ot in _PLAIN_CP_TYPES:
                    st.plain_cp_orders = max(0, st.plain_cp_orders - 1)
                    if rstatic is not None and (rstatic.crown_icons > 0 or rstatic.region_type == "port"):
                        st.plain_cp_crown_or_port = max(0, st.plain_cp_crown_or_port - 1)
                elif orig_ot in _MARCH_TYPES:
                    st.march_orders = max(0, st.march_orders - 1)
                elif orig_ot in _DEFENSE_TYPES:
                    st.def_orders = max(0, st.def_orders - 1)
                elif orig_ot in _SUPPORT_TYPES:
                    st.sup_orders = max(0, st.sup_orders - 1)

                if new_ot in _RAID_TYPES:
                    st.raid_orders += 1
                    revealed_raid_regions.append((h, rid, new_ot))
                elif new_ot in _STAR_CP_TYPES:
                    st.star_cp_orders += 1
                    if rstatic is not None and rstatic.castle_level > 0:
                        st.cp_star_on_castle += 1
                        revealed_cp_star_castles_this_round[h].add(rid)
                elif new_ot in _PLAIN_CP_TYPES:
                    st.plain_cp_orders += 1
                    if rstatic is not None and (rstatic.crown_icons > 0 or rstatic.region_type == "port"):
                        st.plain_cp_crown_or_port += 1
                elif new_ot in _MARCH_TYPES:
                    st.march_orders += 1
                elif new_ot in _DEFENSE_TYPES:
                    st.def_orders += 1
                elif new_ot in _SUPPORT_TYPES:
                    st.sup_orders += 1

        elif t == "action-phase-resolve-raid-began":
            _flush_pending_raids()

        elif t == "action-phase-resolve-march-began":
            _flush_pending_raids()

        elif t == "action-phase-resolve-consolidate-power-began":
            _flush_pending_raids()
            in_cp_resolution = True

        elif t == "turn-begin":
            _flush_pending_raids()
            in_cp_resolution = False

        elif t == "leave-power-token-choice":
            h = str(d.get("house", ""))
            rid = str(d.get("region", ""))
            left_pt = bool(d.get("leftPowerToken"))
            if left_pt and h in pt_tracker:
                pt_tracker[h] = max(0, pt_tracker[h] - 1)
            rstatic = topo.regions.get(rid)
            if h in house_to_label and rstatic is not None and rstatic.castle_level > 0:
                st = stats_by_label[house_to_label[h]]
                st.castle_vacate_choices += 1
                if not left_pt:
                    st.abandoned_castle_count += 1

        elif t == "raid-done":
            raider = d.get("raider")
            raidee = d.get("raidee")
            if d.get("raiderGainedPowerToken") and raider in pt_tracker:
                pt_tracker[raider] += 1
            if d.get("raidedHouseLostPowerToken") and raidee in pt_tracker:
                pt_tracker[raidee] = max(0, pt_tracker[raidee] - 1)

        elif t == "consolidate-power-order-resolved":
            h = str(d.get("house", ""))
            rid = str(d.get("region", ""))
            gain = int(d.get("powerTokenCount", 0))
            if h in pt_tracker:
                pt_tracker[h] += gain
            if h in house_to_label:
                st = stats_by_label[house_to_label[h]]
                st.cp_pt_gained += gain
                rstatic = topo.regions.get(rid)
                if d.get("starred") and rstatic is not None and rstatic.castle_level > 0:
                    st.cp_star_castle_pt_only += 1

        elif t == "player-mustered":
            if in_cp_resolution:
                h = str(d.get("house", ""))
                if h in house_to_label:
                    musterings = d.get("musterings") or []
                    if any(units_list for _, units_list in musterings):
                        stats_by_label[house_to_label[h]].cp_star_mustered += 1

        elif t == "combat-result":
            combat_stats = d.get("stats") or []
            if len(combat_stats) >= 2:
                atk = combat_stats[0]
                def_ = combat_stats[1]
                atk_h = str(atk.get("house", ""))
                if atk_h in house_to_label:
                    st = stats_by_label[house_to_label[atk_h]]
                    st.atk_combats += 1
                    if bool(atk.get("isWinner")) or str(d.get("winner", "")) == atk_h:
                        st.atk_wins += 1
                    atk_pre = (
                        int(atk.get("army", 0))
                        + int(atk.get("orderBonus", 0))
                        + int(atk.get("support", 0))
                    )
                    def_pre = (
                        int(def_.get("army", 0))
                        + int(def_.get("garrison", 0))
                        + int(def_.get("orderBonus", 0))
                        + int(def_.get("support", 0))
                    )
                    if def_pre - atk_pre >= 3:
                        st.suicidal_atks += 1

        elif t == "game-of-thrones-power-tokens-gained":
            for h, gain in d.get("gains") or []:
                hs = str(h)
                if hs in pt_tracker:
                    pt_tracker[hs] += int(gain)

        elif t in ("tywin-lannister-power-tokens-gained", "jamie-lannister-power-tokens-gained"):
            h = str(d.get("house", ""))
            if h in pt_tracker:
                pt_tracker[h] += int(d.get("powerTokensGained", 0))

        elif t == "melisandre-of-asshai-power-tokens-gained":
            h = str(d.get("house", ""))
            if h in pt_tracker:
                pt_tracker[h] += int(d.get("powerTokens", 0))

        elif t == "cersei-lannister-asos-power-tokens-discarded":
            h = str(d.get("affectedHouse", ""))
            if h in pt_tracker:
                pt_tracker[h] = max(0, pt_tracker[h] - int(d.get("powerTokensDiscarded", 0)))

        elif t == "clash-of-kings-bidding-done":
            for bid_val, hs_list in d.get("results") or []:
                bid_amt = int(bid_val)
                for h in hs_list or []:
                    hs = str(h)
                    if hs in pt_tracker:
                        pt_tracker[hs] = max(0, pt_tracker[hs] - bid_amt)
                    if hs in house_to_label:
                        st = stats_by_label[house_to_label[hs]]
                        st.bids_sum += bid_amt
                        st.bids_count += 1

        elif t == "wildling-bidding":
            w_str = int(d.get("wildlingStrength", 0))
            for bid_val, hs_list in d.get("results") or []:
                bid_amt = int(bid_val)
                for h in hs_list or []:
                    hs = str(h)
                    pre_pt = pt_tracker.get(hs, 0)
                    if hs in house_to_label:
                        st = stats_by_label[house_to_label[hs]]
                        st.bids_sum += bid_amt
                        st.bids_count += 1
                        if w_str >= 8 and pre_pt >= 4:
                            st.wildling_rich_opps += 1
                            if bid_amt == 0:
                                st.wildling_rich_zero_bids += 1
                    if hs in pt_tracker:
                        pt_tracker[hs] = max(0, pt_tracker[hs] - bid_amt)

    _flush_pending_raids()


def compute_summary_row(st: ModelStats) -> dict[str, Any]:
    return {
        "model": st.label,
        "seats": st.seats,
        "wins": st.wins,
        "win_pct": round(_pct(st.wins, st.seats), 2),
        "instant_7c_pct": round(_pct(st.instant_7c_wins, st.seats), 2),
        "house_rounds": st.house_rounds,
        # 1. Raids
        "total_raids": st.total_raids,
        "useless_raids": st.useless_raids,
        "useless_raid_pct": round(_pct(st.useless_raids, st.total_raids), 2),
        "raid_no_adjacent_enemy": st.raid_no_adj_enemy_unit,
        "raid_no_adjacent_enemy_pct": round(_pct(st.raid_no_adj_enemy_unit, st.total_raids), 2),
        # 2. Order Mix
        "total_orders": st.total_orders,
        "march_pct": round(_pct(st.march_orders, st.total_orders), 1),
        "def_pct": round(_pct(st.def_orders, st.total_orders), 1),
        "sup_pct": round(_pct(st.sup_orders, st.total_orders), 1),
        "cp_pct": round(_pct(st.plain_cp_orders, st.total_orders), 1),
        "cp_star_pct": round(_pct(st.star_cp_orders, st.total_orders), 1),
        "raid_pct": round(_pct(st.raid_orders, st.total_orders), 1),
        # 3. CP* Mustering
        "cp_star_on_castle": st.cp_star_on_castle,
        "cp_star_mustered": st.cp_star_mustered,
        "cp_star_muster_pct": round(_pct(st.cp_star_mustered, st.cp_star_on_castle), 2),
        "cp_star_per_round": round(
            (st.star_cp_orders / st.house_rounds) if st.house_rounds > 0 else 0.0, 3
        ),
        # 4. Crown PT Efficiency
        "cp_pt_gained": st.cp_pt_gained,
        "cp_pt_per_round": round(
            (st.cp_pt_gained / st.house_rounds) if st.house_rounds > 0 else 0.0, 3
        ),
        "plain_cp_orders": st.plain_cp_orders,
        "plain_cp_crown_or_port": st.plain_cp_crown_or_port,
        "crown_cp_ratio_pct": round(_pct(st.plain_cp_crown_or_port, st.plain_cp_orders), 2),
        # 5. Castle Abandonment
        "castle_vacate_choices": st.castle_vacate_choices,
        "abandoned_castle_count": st.abandoned_castle_count,
        "abandoned_castle_pct": round(
            _pct(st.abandoned_castle_count, st.castle_vacate_choices), 2
        ),
        # 6. Combat
        "atk_combats": st.atk_combats,
        "atk_wins": st.atk_wins,
        "combat_atk_win_pct": round(_pct(st.atk_wins, st.atk_combats), 2),
        "suicidal_atks": st.suicidal_atks,
        "suicidal_atk_pct": round(_pct(st.suicidal_atks, st.atk_combats), 2),
        # 7. Bidding Discipline
        "bids_count": st.bids_count,
        "avg_bid": round((st.bids_sum / st.bids_count) if st.bids_count > 0 else 0.0, 2),
        "wildling_rich_opps": st.wildling_rich_opps,
        "wildling_rich_zero_bids": st.wildling_rich_zero_bids,
        "wildling_zero_bid_when_rich_pct": round(
            _pct(st.wildling_rich_zero_bids, st.wildling_rich_opps), 2
        ),
    }


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "| Model | Seats (Win%) | Useless Raid | No-Enemy Raid | Order Mix (M / D / S / CP / CP* / R) | "
        "CP* Muster% (CP*/R) | CP PT/R (Crown%) | Abandoned Castles | Atk Win% (Suicidal%) | Avg Bid (W>=8 Rich 0-Bid%) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    lines = list(headers)
    for r in rows:
        mix = (
            f"{r['march_pct']:.0f}/{r['def_pct']:.0f}/{r['sup_pct']:.0f}/"
            f"{r['cp_pct']:.0f}/{r['cp_star_pct']:.0f}/{r['raid_pct']:.0f}"
        )
        raid_u = f"{r['useless_raid_pct']:.1f}% ({r['useless_raids']}/{r['total_raids']})"
        raid_e = f"{r['raid_no_adjacent_enemy_pct']:.1f}% ({r['raid_no_adjacent_enemy']}/{r['total_raids']})"
        cp_m = f"{r['cp_star_muster_pct']:.1f}% ({r['cp_star_per_round']:.2f})"
        cp_pt = f"{r['cp_pt_per_round']:.2f} ({r['crown_cp_ratio_pct']:.1f}%)"
        abnd = f"{r['abandoned_castle_count']} ({r['abandoned_castle_pct']:.1f}%)"
        cmb = f"{r['combat_atk_win_pct']:.1f}% ({r['suicidal_atk_pct']:.1f}%)"
        bid = f"{r['avg_bid']:.2f} ({r['wildling_zero_bid_when_rich_pct']:.1f}%)"
        seats_str = f"{r['seats']} ({r['win_pct']:.1f}%)"
        lines.append(
            f"| {r['model']} | {seats_str} | {raid_u} | {raid_e} | {mix} | "
            f"{cp_m} | {cp_pt} | {abnd} | {cmb} | {bid} |"
        )
    return "\n".join(lines)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (_SERVER_DIR / p).resolve()


def discover_match_dirs(replays_dir: Path) -> list[Path]:
    if not replays_dir.is_dir():
        raise FileNotFoundError(f"Replays directory not found: {replays_dir}")
    out: list[Path] = []
    for p in sorted(replays_dir.rglob("local-entire-game.json")):
        if p.is_file():
            out.append(p.parent)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit tactical blunder & macro quality metrics across saved Swords & Ravens replays."
    )
    parser.add_argument(
        "--replays-dir",
        type=str,
        default="ai-training/replays",
        help="Root directory of recorded replay folders.",
    )
    parser.add_argument(
        "--match-dirs",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit match directories to audit instead of scanning --replays-dir.",
    )
    parser.add_argument(
        "--group-by",
        type=str,
        default="model",
        choices=["model", "raw", "category"],
        help="Seat grouping mode (default: model).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write full JSON tactical scorecard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topo = load_static_topology(_SERVER_DIR)

    if args.match_dirs:
        match_dirs = [_resolve_path(m) for m in args.match_dirs]
    else:
        match_dirs = discover_match_dirs(_resolve_path(args.replays_dir))

    if not match_dirs:
        raise RuntimeError("No replay directories containing local-entire-game.json were found.")

    stats_by_label: dict[str, ModelStats] = {}
    for mdir in match_dirs:
        audit_match_dir(mdir, topo, stats_by_label, group_by=args.group_by)

    def _sort_key(st: ModelStats) -> tuple[int, int, str]:
        # Put RL / MCTS / Lookahead models before bot baselines, sorted by version then seats
        is_bot = 1 if st.label in ("MacroDefenseBot", "HeuristicBot", "RandomBot") else 0
        return (is_bot, -st.seats, st.label)

    rows = [compute_summary_row(st) for st in sorted(stats_by_label.values(), key=_sort_key)]

    print(f"Audited {len(match_dirs)} match(es) | group_by={args.group_by}\n")
    print(format_markdown_table(rows))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "matches_audited": len(match_dirs),
            "group_by": args.group_by,
            "models": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON tactical scorecard to: {out_path}")


if __name__ == "__main__":
    main()
