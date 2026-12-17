from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional, Union

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import AgotVecEnv
from eval_bot import (
    _select_next_balanced_seat,
    act_with_prefix_slice,
    build_model_from_checkpoint,
    load_checkpoint,
    resolve_device,
    sample_uniform_legal_actions,
)
from heuristic_bot import select_heuristic_actions
from macro_defense_bot import select_macro_defense_actions
from model import AgotGraphPolicyValueNet

PolicySpec = Union[str, tuple[AgotGraphPolicyValueNet, bool]]
_UPDATE_CKPT_RE = re.compile(r"^update_(\d+)\.pt$")


def _step_policy(
    policy: PolicySpec,
    indices: np.ndarray,
    batch_region: np.ndarray,
    batch_global: np.ndarray,
    batch_mask: np.ndarray,
    batch_cp: np.ndarray,
    player_count: int,
    adjacency: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> np.ndarray:
    if policy == "random":
        return sample_uniform_legal_actions(batch_mask[indices], rng)

    if policy == "heuristic":
        return select_heuristic_actions(
            region_obs=batch_region[indices],
            global_obs=batch_global[indices],
            action_mask=batch_mask[indices],
            current_player=batch_cp[indices],
            player_count=player_count,
            rng=rng,
            adjacency=adjacency,
        )

    if policy == "macro_defense":
        return select_macro_defense_actions(
            region_obs=batch_region[indices],
            global_obs=batch_global[indices],
            action_mask=batch_mask[indices],
            current_player=batch_cp[indices],
            player_count=player_count,
            rng=rng,
            adjacency=adjacency,
        )

    model, deterministic = policy
    return act_with_prefix_slice(
        model,
        batch_region[indices],
        batch_global[indices],
        batch_mask[indices],
        device=device,
        deterministic=deterministic,
    )


def evaluate_matchup(
    env: AgotVecEnv,
    contender: PolicySpec,
    opponent: PolicySpec,
    num_games: int,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Evaluate 1 seat of `contender` vs (P - 1) seats of `opponent`,
    rotating fairly across all P houses on a live AgotVecEnv.
    """
    if num_games < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games}")

    rng = np.random.default_rng(seed)
    p = env.player_count
    n = env.total_envs

    if isinstance(contender, tuple):
        contender[0].eval()
    if isinstance(opponent, tuple):
        opponent[0].eval()

    batch = env.reset()
    seat_of_env = np.array([i % p for i in range(n)], dtype=np.int64)

    games_played = 0
    total_rounds = 0
    total_wins = 0
    instant_wins = 0
    wins_by_house = [0] * p
    games_by_house = [0] * p

    max_batch_steps = max(20000, num_games * 1000)
    step_iter = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        while games_played < num_games:
            if step_iter >= max_batch_steps:
                raise RuntimeError(
                    f"Matchup exceeded max_batch_steps={max_batch_steps} "
                    f"({games_played}/{num_games} games completed)"
                )
            step_iter += 1

            actions = np.empty(n, dtype=np.int64)
            is_contender_turn = batch.current_player == seat_of_env

            if is_contender_turn.any():
                c_idx = np.flatnonzero(is_contender_turn)
                actions[c_idx] = _step_policy(
                    contender,
                    c_idx,
                    batch.region_obs,
                    batch.global_obs,
                    batch.action_mask,
                    batch.current_player,
                    p,
                    env.adjacency,
                    device,
                    rng,
                )

            if (~is_contender_turn).any():
                o_idx = np.flatnonzero(~is_contender_turn)
                actions[o_idx] = _step_policy(
                    opponent,
                    o_idx,
                    batch.region_obs,
                    batch.global_obs,
                    batch.action_mask,
                    batch.current_player,
                    p,
                    env.adjacency,
                    device,
                    rng,
                )

            batch = env.step(actions)

            if batch.dones.any():
                for env_i in np.flatnonzero(batch.dones):
                    if games_played >= num_games:
                        break
                    seat = int(seat_of_env[env_i])
                    winner = int(batch.winners[env_i])
                    rounds = int(batch.rounds[env_i])

                    games_played += 1
                    games_by_house[seat] += 1
                    total_rounds += rounds

                    if winner == seat:
                        total_wins += 1
                        wins_by_house[seat] += 1
                        if rounds < 10:
                            instant_wins += 1

                    seat_of_env[env_i] = -1
                    seat_of_env[env_i] = _select_next_balanced_seat(
                        games_by_house, seat_of_env, p
                    )

    elapsed_sec = time.perf_counter() - t0
    win_rate = total_wins / games_played
    avg_rounds = total_rounds / games_played
    instant_win_rate = instant_wins / games_played

    win_rate_by_house = {
        env.house_ids[s]: (wins_by_house[s] / games_by_house[s] if games_by_house[s] > 0 else 0.0)
        for s in range(p)
    }

    return {
        "games_played": int(games_played),
        "wins": int(total_wins),
        "win_rate": float(win_rate),
        "instant_win_rate": float(instant_win_rate),
        "avg_rounds": float(avg_rounds),
        "win_rate_by_house": win_rate_by_house,
        "games_by_house": {env.house_ids[s]: games_by_house[s] for s in range(p)},
        "wins_by_house": {env.house_ids[s]: wins_by_house[s] for s in range(p)},
        "elapsed_sec": float(elapsed_sec),
    }


def select_historical_checkpoints(
    ckpt_dir: Path,
    max_history: int = 5,
) -> list[tuple[int, Path]]:
    """Discover sorted update_*.pt checkpoints and pick representative progression milestones."""
    found: list[tuple[int, Path]] = []
    for p in ckpt_dir.iterdir():
        if not p.is_file():
            continue
        m = _UPDATE_CKPT_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda item: item[0])

    if len(found) <= max_history:
        return found

    preferred_updates = {25, 100, 250, 500, 1000}
    chosen: dict[int, Path] = {}
    for upd, path in found:
        if upd in preferred_updates and len(chosen) < max_history:
            chosen[upd] = path

    if len(chosen) < max_history:
        for edge_upd, edge_path in (found[0], found[-1]):
            if len(chosen) < max_history:
                chosen.setdefault(edge_upd, edge_path)

    if len(chosen) < max_history:
        indices = np.linspace(0, len(found) - 1, num=max_history, dtype=int)
        for idx in indices:
            upd, path = found[int(idx)]
            if len(chosen) < max_history:
                chosen[upd] = path

    return sorted(chosen.items(), key=lambda item: item[0])


def _infer_player_count(ckpt_dir: Path, cli_players: Optional[int]) -> int:
    for candidate in ("best.pt", "latest.pt"):
        p = ckpt_dir / candidate
        if p.is_file():
            ckpt = load_checkpoint(p, map_location="cpu")
            ckpt_p = int(ckpt["config"]["player_count"])
            if cli_players is not None and cli_players != ckpt_p:
                raise ValueError(
                    f"--players {cli_players} does not match checkpoint {p.name} ({ckpt_p}P)"
                )
            return ckpt_p
    for _, p in select_historical_checkpoints(ckpt_dir, max_history=1):
        ckpt = load_checkpoint(p, map_location="cpu")
        ckpt_p = int(ckpt["config"]["player_count"])
        if cli_players is not None and cli_players != ckpt_p:
            raise ValueError(
                f"--players {cli_players} does not match checkpoint {p.name} ({ckpt_p}P)"
            )
        return ckpt_p
    return cli_players if cli_players is not None else 3


def _infer_encoder_version(ckpt_dir: Path) -> int:
    for candidate in ("best.pt", "latest.pt"):
        p = ckpt_dir / candidate
        if p.is_file():
            ckpt = load_checkpoint(p, map_location="cpu")
            return int(ckpt["config"].get("encoder_version", 1))
    for _, p in select_historical_checkpoints(ckpt_dir, max_history=1):
        ckpt = load_checkpoint(p, map_location="cpu")
        return int(ckpt["config"].get("encoder_version", 1))
    return 1


def format_markdown_table(
    rows: list[dict[str, Any]],
    house_ids: list[str],
    player_count: int,
) -> str:
    baseline = 100.0 / player_count
    lines = [
        f"| Matchup | Mode | Games | Win Rate (vs {baseline:.1f}%) | Instant 7C | Avg Rounds | House Win Rates | Time |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        house_str = ", ".join(
            f"{hid[:3]}:{r['win_rate_by_house'][hid] * 100.0:.0f}%"
            for hid in house_ids
        )
        lines.append(
            f"| {r['matchup']} | {r['mode']} | {r['games_played']} | "
            f"{r['win_rate'] * 100.0:.1f}% ({r['wins']}/{r['games_played']}) | "
            f"{r['instant_win_rate'] * 100.0:.1f}% | {r['avg_rounds']:.2f} | "
            f"{house_str} | {r['elapsed_sec']:.1f}s |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-training tournament evaluator for Swords & Ravens RL checkpoints."
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        required=True,
        help="Checkpoint directory containing best.pt / latest.pt / update_*.pt.",
    )
    parser.add_argument("--players", type=int, default=None, choices=[3, 4, 5, 6])
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="If set, evaluate models only in deterministic (argmax) mode instead of both modes.",
    )
    parser.add_argument(
        "--max-history",
        type=int,
        default=5,
        help="Maximum number of historical update_*.pt checkpoints to play against latest.pt.",
    )
    parser.add_argument(
        "--extra-opponent-ckpt",
        type=str,
        action="append",
        default=[],
        help=(
            "External checkpoint path(s) (repeatable or comma-separated) to play head-to-head "
            "against latest.pt/best.pt across encoder versions."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    device = resolve_device(args.device)
    player_count = _infer_player_count(ckpt_dir, args.players)
    primary_ev = _infer_encoder_version(ckpt_dir)
    modes = [("deterministic", True)] if args.deterministic else [
        ("stochastic", False),
        ("deterministic", True),
    ]

    extra_opp_paths: list[Path] = []
    for raw_item in args.extra_opponent_ckpt:
        for part in raw_item.split(","):
            p_str = part.strip()
            if p_str:
                p_path = Path(p_str)
                if not p_path.is_file():
                    raise FileNotFoundError(f"Extra opponent checkpoint not found: {p_path}")
                extra_opp_paths.append(p_path)

    loaded_primary: dict[str, tuple[AgotGraphPolicyValueNet, dict[str, Any]]] = {}
    for fname in ("best.pt", "latest.pt"):
        path = ckpt_dir / fname
        if path.is_file():
            loaded_primary[fname] = build_model_from_checkpoint(path, device)

    loaded_extra: list[tuple[Path, AgotGraphPolicyValueNet, dict[str, Any]]] = []
    env_encoder_version = primary_ev
    for ext_path in extra_opp_paths:
        ext_model, ext_meta = build_model_from_checkpoint(ext_path, device)
        ext_players = int(ext_meta["config"]["player_count"])
        if ext_players != player_count:
            raise ValueError(
                f"Extra opponent {ext_path} is {ext_players}P, expected {player_count}P."
            )
        ext_ev = int(ext_meta["config"].get("encoder_version", 1))
        env_encoder_version = max(env_encoder_version, ext_ev)
        loaded_extra.append((ext_path, ext_model, ext_meta))

    print(
        f"[AGoT Tournament] ckpt_dir={ckpt_dir} | players={player_count}P | "
        f"encoder=v{primary_ev} (env=v{env_encoder_version}) | games={args.games} | "
        f"workers={args.workers}x{args.envs_per_worker} | device={device}"
    )

    historical = select_historical_checkpoints(ckpt_dir, max_history=args.max_history)
    rows: list[dict[str, Any]] = []

    with AgotVecEnv(
        player_count=player_count,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
        encoder_version=env_encoder_version,
    ) as env:
        match_idx = 0

        # 1. HeuristicBot & MacroDefenseBot baselines
        for label, contender_spec, opponent_spec, mode_tag in (
            ("HeuristicBot vs Random", "heuristic", "random", "heuristic"),
            ("MacroDefenseBot vs Random", "macro_defense", "random", "macro_defense"),
            ("MacroDefenseBot vs HeuristicBot", "macro_defense", "heuristic", "macro_defense"),
        ):
            match_idx += 1
            print(f"[Match {match_idx}] {label} ({args.games} games)...")
            res = evaluate_matchup(
                env,
                contender=contender_spec,
                opponent=opponent_spec,
                num_games=args.games,
                device=device,
                seed=args.seed + match_idx * 101,
            )
            rows.append({"matchup": label, "mode": mode_tag, **res})

        # 2. Primary checkpoints (best.pt / latest.pt) vs Random, HeuristicBot & MacroDefenseBot
        for ckpt_name, (model, ckpt_meta) in loaded_primary.items():
            upd = ckpt_meta.get("update", "?")
            steps = ckpt_meta.get("total_steps", "?")
            for mode_name, det_flag in modes:
                for opp_name, opp_spec in (
                    ("Random", "random"),
                    ("HeuristicBot", "heuristic"),
                    ("MacroDefenseBot", "macro_defense"),
                ):
                    match_idx += 1
                    label = f"{ckpt_name} (upd={upd}, steps={steps}) vs {opp_name}"
                    print(f"[Match {match_idx}] {label} [{mode_name}] ({args.games} games)...")
                    res = evaluate_matchup(
                        env,
                        contender=(model, det_flag),
                        opponent=opp_spec,
                        num_games=args.games,
                        device=device,
                        seed=args.seed + match_idx * 101,
                    )
                    rows.append({"matchup": label, "mode": mode_name, **res})

        # 3. Head-to-head progression: latest.pt (or best.pt) vs historical update_*.pt checkpoints
        anchor_name = "latest.pt" if "latest.pt" in loaded_primary else (
            "best.pt" if "best.pt" in loaded_primary else None
        )
        if anchor_name is not None and historical:
            anchor_model, anchor_meta = loaded_primary[anchor_name]
            anchor_det = bool(args.deterministic)
            anchor_mode = "deterministic" if anchor_det else "stochastic"
            for hist_upd, hist_path in historical:
                hist_model, hist_meta = build_model_from_checkpoint(hist_path, device)
                if int(hist_meta["config"]["player_count"]) != player_count:
                    continue
                match_idx += 1
                label = f"{anchor_name} (upd={anchor_meta.get('update', '?')}) vs {hist_path.name}"
                print(f"[Match {match_idx}] {label} [{anchor_mode}] ({args.games} games)...")
                res = evaluate_matchup(
                    env,
                    contender=(anchor_model, anchor_det),
                    opponent=(hist_model, anchor_det),
                    num_games=args.games,
                    device=device,
                    seed=args.seed + match_idx * 101,
                )
                rows.append({"matchup": label, "mode": anchor_mode, **res})

        # 4. Cross-version / external head-to-head: anchor vs --extra-opponent-ckpt
        if anchor_name is not None and loaded_extra:
            anchor_model, anchor_meta = loaded_primary[anchor_name]
            anchor_upd = anchor_meta.get("update", "?")
            for ext_path, ext_model, ext_meta in loaded_extra:
                ext_ev = int(ext_meta["config"].get("encoder_version", 1))
                ext_upd = ext_meta.get("update", "?")
                ext_label = f"{ext_path.parent.name}/{ext_path.name}"
                for mode_name, det_flag in modes:
                    match_idx += 1
                    label = (
                        f"{anchor_name} (upd={anchor_upd}, v{primary_ev}) "
                        f"vs {ext_label} (upd={ext_upd}, v{ext_ev})"
                    )
                    print(f"[Match {match_idx}] {label} [{mode_name}] ({args.games} games)...")
                    res = evaluate_matchup(
                        env,
                        contender=(anchor_model, det_flag),
                        opponent=(ext_model, det_flag),
                        num_games=args.games,
                        device=device,
                        seed=args.seed + match_idx * 101,
                    )
                    rows.append({"matchup": label, "mode": mode_name, **res})

        md_table = format_markdown_table(rows, env.house_ids, player_count)
        house_ids = list(env.house_ids)

    print("\n## Tournament Evaluation Results\n")
    print(md_table)

    out_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt_dir": str(ckpt_dir),
        "player_count": player_count,
        "encoder_version": env_encoder_version,
        "house_ids": house_ids,
        "games_per_matchup": args.games,
        "device": str(device),
        "random_baseline": 1.0 / player_count,
        "results": rows,
    }
    out_path = ckpt_dir / "tournament_results.json"
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    os.replace(str(tmp_path), str(out_path))
    print(f"\nSaved tournament JSON report to: {out_path}")


if __name__ == "__main__":
    main()
