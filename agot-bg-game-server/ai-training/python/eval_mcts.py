from __future__ import annotations

import argparse
import json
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
    run_parallel_mcts_games,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate batched GPU-accelerated MCTS against raw RL, checkpoints, or heuristic baselines."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ai-training/checkpoints/3p_4070ti_v3/latest.pt",
        help="Path to primary trained .pt checkpoint used by MCTS.",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="raw_self",
        choices=["raw_self", "checkpoint", "macro_defense", "heuristic", "random"],
        help="Opponent controller for non-MCTS seats.",
    )
    parser.add_argument(
        "--opponent-ckpt",
        type=str,
        default=None,
        help="Path to opponent .pt checkpoint (required when --opponent checkpoint).",
    )
    parser.add_argument("--games", type=int, default=30, help="Total evaluation games.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel mctsWorker.ts subprocesses.")
    parser.add_argument("--sims", type=int, default=32, help="MCTS simulations per search.")
    parser.add_argument("--c-puct", type=float, default=1.5, help="PUCT exploration constant.")
    parser.add_argument("--max-depth", type=int, default=24, help="Maximum tree depth per simulation.")
    parser.add_argument("--leaf-batch", type=int, default=4, help="Virtual-loss leaf batch per worker.")
    parser.add_argument("--fpu-reduction", type=float, default=0.1, help="First Play Urgency reduction.")
    add_lookahead_cli_args(parser)
    parser.add_argument(
        "--all-phases",
        action="store_true",
        help=(
            "Search every MicroPhase with MCTS instead of only key strategic phases "
            f"{list(DEFAULT_MCTS_SEARCH_PHASES)}."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="MCTS root action temperature.")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.0, help="Root Dirichlet noise alpha.")
    parser.add_argument("--dirichlet-eps", type=float, default=0.0, help="Root Dirichlet noise weight.")
    parser.add_argument(
        "--opp-deterministic",
        action="store_true",
        help="Run raw_self / checkpoint opponent seats deterministically (argmax) instead of stochastic.",
    )
    parser.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast.")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (cuda | cpu | auto).")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed.")
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write JSON evaluation summary.",
    )
    return parser.parse_args()


def summarize_mcts_eval(
    run_result: dict[str, Any],
    specs: list[MctsGameSpec],
    search_cfg: Optional[MctsSearchConfig] = None,
) -> dict[str, Any]:
    games = run_result["games"]
    house_ids: list[str] = run_result["house_ids"]
    p = int(run_result["player_count"])

    seat_by_game = {s.game_index: int((s.metadata or {})["mcts_seat"]) for s in specs}

    games_played = len(games)
    total_wins = 0
    instant_wins = 0
    total_rounds = 0
    wins_by_house = [0] * p
    games_by_house = [0] * p

    for g in games:
        g_idx = int(g["game_index"])
        seat = seat_by_game[g_idx]
        winner = int(g["winner"])
        rounds = int(g["rounds"])

        games_by_house[seat] += 1
        total_rounds += rounds
        if winner == seat:
            total_wins += 1
            wins_by_house[seat] += 1
            if rounds < 10:
                instant_wins += 1

    win_rate = total_wins / games_played if games_played > 0 else 0.0
    instant_win_rate = instant_wins / games_played if games_played > 0 else 0.0
    avg_rounds = total_rounds / games_played if games_played > 0 else 0.0

    out: dict[str, Any] = {
        "games_played": games_played,
        "wins": total_wins,
        "win_rate": float(win_rate),
        "parity_baseline": 1.0 / p,
        "instant_wins": instant_wins,
        "instant_win_rate": float(instant_win_rate),
        "avg_rounds": float(avg_rounds),
        "win_rate_by_house": {
            house_ids[s]: (wins_by_house[s] / games_by_house[s] if games_by_house[s] > 0 else 0.0)
            for s in range(p)
        },
        "wins_by_house": {house_ids[s]: wins_by_house[s] for s in range(p)},
        "games_by_house": {house_ids[s]: games_by_house[s] for s in range(p)},
        "total_searches": int(run_result["total_searches"]),
        "total_sims": int(run_result["total_sims"]),
        "avg_search_depth": float(run_result["avg_search_depth"]),
        "searches_per_sec": float(run_result["searches_per_sec"]),
        "total_eval_batches": int(run_result["total_eval_batches"]),
        "avg_eval_batch": float(run_result["avg_eval_batch"]),
        "elapsed_sec": float(run_result["elapsed_sec"]),
    }
    if search_cfg is not None:
        out["search_mode"] = search_cfg.search_mode
        if search_cfg.search_mode == "lookahead":
            out["lookahead"] = {
                "top_k": int(search_cfg.top_k),
                "horizon": int(search_cfg.horizon),
                "rollouts_per_action": int(search_cfg.rollouts_per_action),
                "sim_rollouts_on_hidden": int(search_cfg.sim_rollouts_on_hidden),
                "pikl_temp": float(search_cfg.pikl_temp),
                "rollout_sample_temp": float(search_cfg.rollout_sample_temp),
            }
    return out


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

    model, ckpt = build_model_from_checkpoint(ckpt_path, device)
    ckpt_cfg = ckpt["config"]
    player_count = int(ckpt_cfg["player_count"])
    encoder_version = int(ckpt_cfg.get("encoder_version", 1))
    ckpt_label = format_checkpoint_label(ckpt_path)

    opponent_evaluator: Optional[BatchedGpuEvaluator] = None
    opp_label = args.opponent
    if args.opponent == "checkpoint":
        if not args.opponent_ckpt:
            raise ValueError("--opponent-ckpt is required when --opponent checkpoint is selected.")
        opp_path = resolve_input_path(args.opponent_ckpt)
        if not opp_path.is_file():
            raise FileNotFoundError(f"Opponent checkpoint not found: {opp_path}")
        opp_model, opp_ckpt = build_model_from_checkpoint(opp_path, device)
        opp_players = int(opp_ckpt["config"]["player_count"])
        if opp_players != player_count:
            raise ValueError(
                f"Opponent checkpoint {opp_path} is {opp_players}P, expected {player_count}P."
            )
        encoder_version = max(encoder_version, int(opp_ckpt["config"].get("encoder_version", 1)))
        opponent_evaluator = BatchedGpuEvaluator(
            opp_model,
            device=device,
            use_bf16=not args.no_bf16,
            warmup=True,
        )
        opp_label = f"checkpoint ({format_checkpoint_label(opp_path)})"
    elif args.opponent_ckpt is not None:
        raise ValueError("--opponent-ckpt was provided, so please pass --opponent checkpoint.")
    elif args.opponent == "raw_self":
        opp_label = f"raw_self ({ckpt_label}, {'det' if args.opp_deterministic else 'stoch'})"

    primary_evaluator = BatchedGpuEvaluator(
        model,
        device=device,
        use_bf16=not args.no_bf16,
        warmup=True,
    )

    search_cfg = MctsSearchConfig(
        sims=args.sims,
        c_puct=args.c_puct,
        max_depth=args.max_depth,
        leaf_batch=args.leaf_batch,
        temperature=args.temperature,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_eps=args.dirichlet_eps,
        fpu_reduction=args.fpu_reduction,
        search_mode=args.search_mode,
        top_k=args.top_k,
        horizon=args.horizon,
        rollouts_per_action=args.rollouts_per_action,
        sim_rollouts_on_hidden=args.sim_rollouts_on_hidden,
        pikl_temp=args.pikl_temp,
        rollout_sample_temp=args.rollout_sample_temp,
        use_crn=not bool(args.no_crn),
        use_combat_solver=not bool(args.no_combat_solver),
    )
    search_phases = None if args.all_phases else DEFAULT_MCTS_SEARCH_PHASES

    specs: list[MctsGameSpec] = []
    for idx in range(args.games):
        mcts_seat = idx % player_count
        seat_controllers = [
            "mcts" if s == mcts_seat else args.opponent for s in range(player_count)
        ]
        specs.append(
            MctsGameSpec(
                game_index=idx,
                seed=int(args.seed) + idx * 1009,
                seat_controllers=seat_controllers,
                metadata={"mcts_seat": mcts_seat},
            )
        )

    phase_mode = "all_phases" if args.all_phases else f"key_{len(DEFAULT_MCTS_SEARCH_PHASES)}_phases"
    print(
        f"[AGoT MCTS Eval] ckpt={ckpt_label} (v{encoder_version}, {player_count}P) | "
        f"opponent={opp_label} | games={args.games} | workers={min(args.workers, args.games)} | "
        f"{search_cfg.describe()} | {phase_mode} | "
        f"device={device} ({'bf16' if primary_evaluator.use_bf16 else 'fp32'})",
        flush=True,
    )

    completed_counter = {"n": 0, "wins": 0}
    house_names_fallback = [f"seat{i}" for i in range(player_count)]

    def _on_done(g: dict[str, Any]) -> None:
        completed_counter["n"] += 1
        mcts_seat = int(g["metadata"]["mcts_seat"])
        won = int(g["winner"]) == mcts_seat
        if won:
            completed_counter["wins"] += 1
        wr_now = 100.0 * completed_counter["wins"] / completed_counter["n"]
        print(
            f"  [{completed_counter['n']:>2}/{args.games}] game={g['game_index']:>2} "
            f"seat={mcts_seat} | {'WIN ' if won else 'LOSS'} | R{g['rounds']:<2} "
            f"{g['episode_steps']:>3} steps | searches={g['searches']:>3} "
            f"(depth={g['avg_depth']:.1f}) | running_wr={wr_now:5.1f}%",
            flush=True,
        )

    t0 = time.perf_counter()
    run_result = run_parallel_mcts_games(
        game_specs=specs,
        primary_evaluator=primary_evaluator,
        search_cfg=search_cfg,
        num_workers=args.workers,
        encoder_version=encoder_version,
        opponent_evaluator=opponent_evaluator,
        search_phases=search_phases,
        opponent_deterministic=bool(args.opp_deterministic),
        fast_phase_deterministic=True,
        collect_exports=False,
        record_timeline=False,
        on_game_complete=_on_done,
        base_seed=args.seed,
    )
    wall_elapsed = time.perf_counter() - t0
    summary = summarize_mcts_eval(run_result, specs, search_cfg=search_cfg)

    parity_pct = summary["parity_baseline"] * 100.0
    wr_pct = summary["win_rate"] * 100.0
    delta_pct = wr_pct - parity_pct

    print("\n==================== MCTS EVALUATION SUMMARY ====================")
    print(f"Checkpoint        : {ckpt_label} (encoder v{encoder_version})")
    print(f"Opponent          : {opp_label}")
    if search_cfg.search_mode == "lookahead":
        print(
            f"Lookahead Config  : top_k={search_cfg.top_k}, horizon={search_cfg.horizon}, "
            f"rollouts_per_action={search_cfg.rollouts_per_action}, "
            f"sim_rollouts_on_hidden={search_cfg.sim_rollouts_on_hidden}, "
            f"pikl_temp={search_cfg.pikl_temp}, rollout_sample_temp={search_cfg.rollout_sample_temp}, "
            f"{phase_mode}"
        )
    else:
        print(
            f"MCTS Config       : sims={args.sims}, c_puct={args.c_puct}, max_depth={args.max_depth}, "
            f"leaf_batch={args.leaf_batch}, fpu={args.fpu_reduction}, {phase_mode}"
        )
    print(f"Device / Workers  : {device} ({'BF16' if primary_evaluator.use_bf16 else 'FP32'}) | {min(args.workers, args.games)} workers")
    print(f"Games Played      : {summary['games_played']} ({wall_elapsed:.2f} s)")
    print(
        f"Overall Win Rate  : {wr_pct:.2f}% ({summary['wins']}/{summary['games_played']}) "
        f"[vs {parity_pct:.1f}% parity: {delta_pct:+.1f}%]"
    )
    print(f"7-Castle Instant  : {summary['instant_win_rate'] * 100.0:.2f}% ({summary['instant_wins']}/{summary['games_played']}, <10 rounds)")
    print(f"Avg Rounds / Game : {summary['avg_rounds']:.2f}")
    print(f"Total Searches    : {summary['total_searches']} (total sims={summary['total_sims']})")
    print(f"Avg Search Depth  : {summary['avg_search_depth']:.2f}")
    print(
        f"Throughput        : {summary['searches_per_sec']:.2f} searches/s | "
        f"avg GPU eval batch={summary['avg_eval_batch']:.2f} leaves"
    )
    print("Per-House Win Rates:")
    for hid in run_result["house_ids"] or house_names_fallback:
        w = summary["wins_by_house"][hid]
        g = summary["games_by_house"][hid]
        hr = summary["win_rate_by_house"][hid] * 100.0
        print(f"  - {hid.ljust(11)} : {hr:5.1f}% ({w}/{g})")
    print("=================================================================")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved JSON summary to: {out_path}")


if __name__ == "__main__":
    main()
