from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_bot import build_model_from_checkpoint, resolve_device
from mcts_runner import (
    DEFAULT_MCTS_SEARCH_PHASES,
    BatchedGpuEvaluator,
    MctsGameSpec,
    MctsSearchConfig,
    add_lookahead_cli_args,
    format_checkpoint_label,
    resolve_input_path,
    resolve_output_dir,
    run_parallel_mcts_games,
)

_MODE_TO_CATEGORY = {
    "vs_raw": "rl_mcts_vs_raw",
    "mirror": "rl_mcts_mirror",
    "vs_macro": "rl_mcts_vs_macro",
}

_HOUSE_IDS_BY_PLAYER_COUNT: dict[int, tuple[str, ...]] = {
    3: ("baratheon", "lannister", "stark"),
    4: ("baratheon", "greyjoy", "lannister", "stark"),
    5: ("baratheon", "greyjoy", "lannister", "stark", "tyrell"),
    6: ("baratheon", "greyjoy", "lannister", "martell", "stark", "tyrell"),
}


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    is_compact = path.name == "local-entire-game.json"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            separators=(",", ":") if is_compact else None,
            indent=None if is_compact else 2,
        )
    os.replace(str(tmp), str(path))


def _allocate_match_dir(
    out_dir: Path,
    mode: str,
    match_idx_1based: int,
    mcts_seat: int,
    house_ids: list[str],
) -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if mode == "mirror":
        slug = "rl_mcts_mirror"
    else:
        house_short = house_ids[mcts_seat][:3]
        slug = f"rl_mcts_{house_short}_{mode}"
    base_id = f"{stamp}_{match_idx_1based:02d}_{slug}"
    candidate = out_dir / base_id
    suffix = 2
    while candidate.exists():
        candidate = out_dir / f"{base_id}_{suffix}"
        suffix += 1
    return candidate.name, candidate


def _build_seat_metadata(
    mode: str,
    match_idx_1based: int,
    mcts_seat: int,
    house_ids: list[str],
    ckpt_label: str,
    search_cfg: MctsSearchConfig,
) -> tuple[list[str], dict[str, str], str]:
    seat_names: list[str] = []
    seat_controllers: dict[str, str] = {}
    if search_cfg.search_mode == "lookahead":
        ctrl_tag = f"lookahead-k{search_cfg.top_k}h{search_cfg.horizon}"
        title_tag = f"Lookahead(K={search_cfg.top_k},H={search_cfg.horizon})"
    else:
        ctrl_tag = f"mcts-{search_cfg.sims}"
        title_tag = f"MCTS-{search_cfg.sims}"

    if mode == "mirror":
        for hid in house_ids:
            seat_names.append(f"MCTS_{hid.capitalize()}")
            seat_controllers[hid] = f"{ctrl_tag} ({ckpt_label})"
        title = f"{title_tag} Mirror #{match_idx_1based} ({ckpt_label})"
        return seat_names, seat_controllers, title

    opp_counter = 0
    for i, hid in enumerate(house_ids):
        if i == mcts_seat:
            seat_names.append("MCTS_Bot")
            seat_controllers[hid] = f"{ctrl_tag} ({ckpt_label})"
        else:
            opp_counter += 1
            if mode == "vs_raw":
                seat_names.append(f"RawRL_{opp_counter}")
                seat_controllers[hid] = f"rl ({ckpt_label})"
            elif mode == "vs_macro":
                seat_names.append(f"MacroDefense_{opp_counter}")
                seat_controllers[hid] = "macro_defense"
            else:
                raise ValueError(f"Unsupported mode: {mode}")

    mcts_house_cap = house_ids[mcts_seat].capitalize()
    if mode == "vs_raw":
        title = f"{title_tag} ({mcts_house_cap}) vs Raw RL"
    elif mode == "vs_macro":
        title = f"{title_tag} ({mcts_house_cap}) vs MacroDefenseBot"
    else:
        title = f"{title_tag} Match #{match_idx_1based}"
    return seat_names, seat_controllers, title


def save_recorded_match(
    game_result: dict[str, Any],
    house_ids: list[str],
    ckpt_label: str,
    search_cfg: MctsSearchConfig,
    out_dir: Path,
) -> dict[str, Any]:
    meta_info = game_result.get("metadata") or {}
    mode = str(meta_info["mode"])
    category = str(meta_info["category"])
    match_idx_1based = int(meta_info["match_idx_1based"])
    mcts_seat = int(meta_info["mcts_seat"])
    p = len(house_ids)

    _, seat_controllers, title = _build_seat_metadata(
        mode=mode,
        match_idx_1based=match_idx_1based,
        mcts_seat=mcts_seat,
        house_ids=house_ids,
        ckpt_label=ckpt_label,
        search_cfg=search_cfg,
    )

    export_data = game_result["export"]
    value_timeline = list(game_result.get("value_timeline") or [])

    match_id, match_dir = _allocate_match_dir(
        out_dir=out_dir,
        mode=mode,
        match_idx_1based=match_idx_1based,
        mcts_seat=mcts_seat,
        house_ids=house_ids,
    )
    match_dir.mkdir(parents=True, exist_ok=True)
    game_path = match_dir / "local-entire-game.json"
    meta_path = match_dir / "meta.json"

    winner_house_id = export_data.get("winnerHouseId")
    rounds = int(export_data.get("rounds", game_result["rounds"]))
    win_type = export_data.get("winType")
    final_standings = export_data.get("finalStandings", [])
    episode_steps = int(game_result["episode_steps"])

    meta: dict[str, Any] = {
        "id": match_id,
        "title": title,
        "category": category,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "playerCount": p,
        "checkpoint": ckpt_label,
        "searchMode": search_cfg.search_mode,
        "sims": int(search_cfg.sims),
        "cPuct": float(search_cfg.c_puct),
        "maxDepth": int(search_cfg.max_depth),
        "leafBatch": int(search_cfg.leaf_batch),
        "fpuReduction": float(search_cfg.fpu_reduction),
        "deterministic": bool(search_cfg.temperature <= 1e-6),
        "seatControllers": seat_controllers,
        "winner": winner_house_id,
        "winType": win_type,
        "rounds": rounds,
        "episodeSteps": episode_steps,
        "finalStandings": final_standings,
        "valueTimeline": value_timeline,
    }
    if search_cfg.search_mode == "lookahead":
        meta.update(
            {
                "topK": int(search_cfg.top_k),
                "horizon": int(search_cfg.horizon),
                "rolloutsPerAction": int(search_cfg.rollouts_per_action),
                "simRolloutsOnHidden": int(search_cfg.sim_rollouts_on_hidden),
                "piklTemp": float(search_cfg.pikl_temp),
                "rolloutSampleTemp": float(search_cfg.rollout_sample_temp),
            }
        )

    _write_json_atomic(game_path, export_data["serializedGame"])
    _write_json_atomic(meta_path, meta)

    return {
        "id": match_id,
        "title": title,
        "category": category,
        "createdAt": meta["createdAt"],
        "playerCount": p,
        "checkpoint": ckpt_label,
        "sims": int(search_cfg.sims),
        "seatControllers": seat_controllers,
        "winner": winner_house_id,
        "winType": win_type,
        "rounds": rounds,
        "episodeSteps": episode_steps,
        "searches": int(game_result.get("searches", 0)),
        "avgDepth": round(float(game_result.get("avg_depth", 0.0)), 2),
        "finalStandings": final_standings,
        "valuePoints": len(value_timeline),
        "logCount": int(game_result.get("log_count", 0)),
        "matchDir": str(match_dir),
        "metaPath": str(meta_path),
        "gamePath": str(game_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record complete MCTS Swords & Ravens matches with rootQ/Critic value timelines for Replay Studio."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ai-training/checkpoints/3p_4070ti_v3/latest.pt",
        help="Path to primary trained .pt checkpoint.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="vs_raw",
        choices=["vs_raw", "mirror", "vs_macro"],
        help="Matchup mode to record.",
    )
    parser.add_argument("--games", type=int, default=3, help="Number of matches to record.")
    parser.add_argument("--sims", type=int, default=32, help="MCTS simulations per search.")
    parser.add_argument("--c-puct", type=float, default=1.5, help="PUCT exploration constant.")
    parser.add_argument("--max-depth", type=int, default=24, help="Maximum tree depth per simulation.")
    parser.add_argument("--leaf-batch", type=int, default=4, help="Virtual-loss leaf batch per worker.")
    parser.add_argument("--fpu-reduction", type=float, default=0.1, help="First Play Urgency reduction.")
    add_lookahead_cli_args(parser)
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Parallel mctsWorker.ts subprocesses (clamped to --games).",
    )
    parser.add_argument(
        "--all-phases",
        action="store_true",
        help="Search all MicroPhases instead of only key strategic phases.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="MCTS action selection temperature (defaults to 0.0 for vs_raw/vs_macro, 0.35 for mirror).",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=float,
        default=None,
        help="Root Dirichlet noise alpha (defaults to 0.0 for vs_raw/vs_macro, 0.3 for mirror).",
    )
    parser.add_argument(
        "--dirichlet-eps",
        type=float,
        default=None,
        help="Root Dirichlet noise weight (defaults to 0.0 for vs_raw/vs_macro, 0.10 for mirror).",
    )
    parser.add_argument(
        "--opp-deterministic",
        action="store_true",
        help="Use deterministic argmax for raw_self opponent seats in vs_raw mode.",
    )
    parser.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ai-training/replays",
        help="Output directory where <match_id>/ folders are written.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (cuda | cpu | auto).")
    parser.add_argument("--seed", type=int, default=40401, help="Base RNG seed.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout instead of text logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.games < 1:
        raise ValueError(f"--games must be >= 1, got {args.games}")
    if args.sims < 1:
        raise ValueError(f"--sims must be >= 1, got {args.sims}")

    device = resolve_device(args.device)
    ckpt_path = resolve_input_path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = resolve_output_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = build_model_from_checkpoint(ckpt_path, device)
    ckpt_cfg = ckpt["config"]
    player_count = int(ckpt_cfg["player_count"])
    encoder_version = int(ckpt_cfg.get("encoder_version", 1))
    ckpt_label = format_checkpoint_label(ckpt_path)

    primary_evaluator = BatchedGpuEvaluator(
        model,
        device=device,
        use_bf16=not args.no_bf16,
        warmup=True,
    )

    is_mirror = args.mode == "mirror"
    temperature = float(args.temperature) if args.temperature is not None else (0.35 if is_mirror else 0.0)
    dirichlet_alpha = (
        float(args.dirichlet_alpha) if args.dirichlet_alpha is not None else (0.3 if is_mirror else 0.0)
    )
    dirichlet_eps = (
        float(args.dirichlet_eps) if args.dirichlet_eps is not None else (0.10 if is_mirror else 0.0)
    )

    search_cfg = MctsSearchConfig(
        sims=args.sims,
        c_puct=args.c_puct,
        max_depth=args.max_depth,
        leaf_batch=args.leaf_batch,
        temperature=temperature,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_eps=dirichlet_eps,
        fpu_reduction=args.fpu_reduction,
        search_mode=args.search_mode,
        top_k=args.top_k,
        horizon=args.horizon,
        rollouts_per_action=args.rollouts_per_action,
        sim_rollouts_on_hidden=args.sim_rollouts_on_hidden,
        pikl_temp=args.pikl_temp,
        rollout_sample_temp=args.rollout_sample_temp,
    )
    search_phases = None if args.all_phases else DEFAULT_MCTS_SEARCH_PHASES

    canonical_houses = list(
        _HOUSE_IDS_BY_PLAYER_COUNT.get(player_count, tuple(f"house{i}" for i in range(player_count)))
    )
    category = _MODE_TO_CATEGORY[args.mode]

    specs: list[MctsGameSpec] = []
    for idx in range(1, args.games + 1):
        mcts_seat = (idx - 1) % player_count
        if args.mode == "mirror":
            seat_controllers = ["mcts"] * player_count
        elif args.mode == "vs_raw":
            seat_controllers = ["mcts" if s == mcts_seat else "raw_self" for s in range(player_count)]
        elif args.mode == "vs_macro":
            seat_controllers = [
                "mcts" if s == mcts_seat else "macro_defense" for s in range(player_count)
            ]
        else:
            raise ValueError(f"Unsupported mode: {args.mode}")

        seat_names, _, _ = _build_seat_metadata(
            mode=args.mode,
            match_idx_1based=idx,
            mcts_seat=mcts_seat,
            house_ids=canonical_houses,
            ckpt_label=ckpt_label,
            search_cfg=search_cfg,
        )
        specs.append(
            MctsGameSpec(
                game_index=idx - 1,
                seed=int(args.seed) + idx * 1009,
                seat_controllers=seat_controllers,
                seat_names=seat_names,
                metadata={
                    "mode": args.mode,
                    "category": category,
                    "match_idx_1based": idx,
                    "mcts_seat": mcts_seat,
                },
            )
        )

    log_stream = sys.stderr if args.json else sys.stdout
    print(
        f"[AGoT MCTS Recorder] mode={args.mode} (category={category}) | matches={len(specs)} | "
        f"players={player_count}P | encoder=v{encoder_version} | {search_cfg.describe()} | "
        f"ckpt={ckpt_label} | device={device} ({'bf16' if primary_evaluator.use_bf16 else 'fp32'}) | out={out_dir}",
        file=log_stream,
        flush=True,
    )

    recorded: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    def _on_complete(game_res: dict[str, Any]) -> None:
        live_houses = list(game_res.get("house_ids") or canonical_houses)
        summary = save_recorded_match(
            game_result=game_res,
            house_ids=live_houses,
            ckpt_label=ckpt_label,
            search_cfg=search_cfg,
            out_dir=out_dir,
        )
        recorded.append(summary)
        standings_str = ", ".join(
            f"{s['houseId'][:3].upper()}:{s['victoryPoints']}VP"
            for s in summary["finalStandings"]
        )
        idx_1b = int((game_res.get("metadata") or {})["match_idx_1based"])
        print(
            f"  [{idx_1b}/{len(specs)}] {summary['id']} | winner={summary['winner']} "
            f"({summary['winType']}, R{summary['rounds']}, {summary['episodeSteps']} steps, "
            f"{summary['searches']} searches, depth={summary['avgDepth']:.1f}, "
            f"{summary['valuePoints']} valPts) [{standings_str}]",
            file=log_stream,
            flush=True,
        )

    run_parallel_mcts_games(
        game_specs=specs,
        primary_evaluator=primary_evaluator,
        search_cfg=search_cfg,
        num_workers=args.workers,
        encoder_version=encoder_version,
        search_phases=search_phases,
        opponent_deterministic=bool(args.opp_deterministic),
        fast_phase_deterministic=True,
        collect_exports=True,
        record_timeline=True,
        on_game_complete=_on_complete,
        base_seed=args.seed,
    )

    total_sec = time.perf_counter() - t_all
    recorded.sort(key=lambda r: r["id"])

    if args.json:
        payload = {
            "ok": True,
            "mode": args.mode,
            "category": category,
            "playerCount": player_count,
            "checkpoint": ckpt_label,
            "searchMode": search_cfg.search_mode,
            "sims": int(args.sims),
            "outDir": str(out_dir),
            "count": len(recorded),
            "elapsedSec": round(total_sec, 3),
            "matches": recorded,
        }
        print(json.dumps(payload, indent=2), flush=True)
    else:
        print(
            f"\n[AGoT MCTS Recorder] Completed {len(recorded)} match(es) in {total_sec:.2f}s -> {out_dir}"
        )


if __name__ == "__main__":
    main()
