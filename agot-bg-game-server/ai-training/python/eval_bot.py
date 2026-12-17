from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Optional, Union

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import AgotVecEnv
from model import AgotGraphPolicyValueNet


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def load_checkpoint(path: Union[str, Path], map_location: Any = "cpu") -> dict[str, Any]:
    """Load a checkpoint safely across PyTorch 1.12 and PyTorch 2.x+."""
    kwargs: dict[str, Any] = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


def build_model_from_checkpoint(
    ckpt_or_path: Union[str, Path, dict[str, Any]],
    device: torch.device,
) -> tuple[AgotGraphPolicyValueNet, dict[str, Any]]:
    """Construct an AgotGraphPolicyValueNet and load weights from a checkpoint."""
    ckpt = (
        ckpt_or_path
        if isinstance(ckpt_or_path, dict)
        else load_checkpoint(ckpt_or_path, map_location=device)
    )
    cfg = ckpt["config"]
    model = AgotGraphPolicyValueNet(
        num_regions=int(cfg["num_regions"]),
        region_feat_dim=int(cfg["region_feat_dim"]),
        global_feat_dim=int(cfg["global_feat_dim"]),
        action_dim=int(cfg["action_dim"]),
        player_count=int(cfg["player_count"]),
        d_model=int(cfg.get("d_model", 128)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 3)),
        adjacency=cfg.get("adjacency"),
        enable_aux_heads=bool(cfg.get("enable_aux_heads", False)),
        enable_intent_head=bool(cfg.get("enable_intent_head", False)),
        value_num_bins=int(cfg.get("value_num_bins", 1)),
    ).to(device)
    incompat = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys loading checkpoint: {incompat.unexpected_keys}")
    bad_missing = [
        k for k in incompat.missing_keys if k not in ("value_bin_centers", "value_bin_edges")
    ]
    if bad_missing:
        raise RuntimeError(f"Missing keys loading checkpoint: {bad_missing}")
    model.eval()
    return model, ckpt


def sample_uniform_legal_actions(
    action_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one uniformly random legal action per row of a binary [B, A] mask."""
    scores = rng.uniform(1e-6, 1.0, size=action_mask.shape) * action_mask
    return scores.argmax(axis=1).astype(np.int64, copy=False)


def _select_next_balanced_seat(
    games_by_house: list[int],
    eval_seat_of_env: np.ndarray,
    player_count: int,
) -> int:
    active_counts = [0] * player_count
    for s in eval_seat_of_env:
        if 0 <= int(s) < player_count:
            active_counts[int(s)] += 1
    return min(range(player_count), key=lambda s: (games_by_house[s] + active_counts[s], s))


def act_with_prefix_slice(
    model: AgotGraphPolicyValueNet,
    reg_np: np.ndarray,
    glob_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    deterministic: bool,
) -> np.ndarray:
    """Run model.act, slicing observation prefix dims if env uses a newer encoder version."""
    if model.region_feat_dim < reg_np.shape[-1]:
        reg_np = np.ascontiguousarray(reg_np[:, :, : model.region_feat_dim])
    elif model.region_feat_dim > reg_np.shape[-1]:
        raise ValueError(
            f"Model expects region_feat_dim={model.region_feat_dim}, env produced {reg_np.shape[-1]}"
        )
    if model.global_feat_dim < glob_np.shape[-1]:
        glob_np = np.ascontiguousarray(glob_np[:, : model.global_feat_dim])
    elif model.global_feat_dim > glob_np.shape[-1]:
        raise ValueError(
            f"Model expects global_feat_dim={model.global_feat_dim}, env produced {glob_np.shape[-1]}"
        )
    reg_t = torch.from_numpy(reg_np).to(device)
    glob_t = torch.from_numpy(glob_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    act_t, _, _, _ = model.act(reg_t, glob_t, mask_t, deterministic=deterministic)
    return act_t.cpu().numpy().astype(np.int64, copy=False)


def _run_evaluation_loop(
    model: AgotGraphPolicyValueNet,
    env: AgotVecEnv,
    num_games: int,
    device: torch.device,
    deterministic: bool,
    opponent_model: Optional[AgotGraphPolicyValueNet],
    seed: int,
) -> dict[str, Any]:
    if num_games < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games}")

    rng = np.random.default_rng(seed)
    p = env.player_count
    n = env.total_envs

    was_training = model.training
    opp_was_training = opponent_model.training if opponent_model is not None else False
    model.eval()
    if opponent_model is not None:
        opponent_model.eval()

    try:
        batch = env.reset()
        eval_seat_of_env = np.array([i % p for i in range(n)], dtype=np.int64)

        games_played = 0
        total_rounds = 0
        total_wins = 0
        model_instant_wins = 0
        wins_by_house = [0] * p
        games_by_house = [0] * p

        max_batch_steps = max(20000, num_games * 1000)
        step_iter = 0

        with torch.no_grad():
            while games_played < num_games:
                if step_iter >= max_batch_steps:
                    raise RuntimeError(
                        f"Evaluation exceeded max_batch_steps={max_batch_steps} "
                        f"({games_played}/{num_games} games completed)"
                    )
                step_iter += 1

                actions = np.empty(n, dtype=np.int64)
                is_eval_turn = batch.current_player == eval_seat_of_env

                if is_eval_turn.any():
                    idx = np.flatnonzero(is_eval_turn)
                    actions[idx] = act_with_prefix_slice(
                        model,
                        batch.region_obs[idx],
                        batch.global_obs[idx],
                        batch.action_mask[idx],
                        device=device,
                        deterministic=deterministic,
                    )

                if (~is_eval_turn).any():
                    opp_idx = np.flatnonzero(~is_eval_turn)
                    if opponent_model is None:
                        actions[opp_idx] = sample_uniform_legal_actions(
                            batch.action_mask[opp_idx], rng
                        )
                    else:
                        actions[opp_idx] = act_with_prefix_slice(
                            opponent_model,
                            batch.region_obs[opp_idx],
                            batch.global_obs[opp_idx],
                            batch.action_mask[opp_idx],
                            device=device,
                            deterministic=deterministic,
                        )

                batch = env.step(actions)

                if batch.dones.any():
                    for env_i in np.flatnonzero(batch.dones):
                        if games_played >= num_games:
                            break
                        seat = int(eval_seat_of_env[env_i])
                        winner = int(batch.winners[env_i])
                        rounds = int(batch.rounds[env_i])

                        games_played += 1
                        games_by_house[seat] += 1
                        total_rounds += rounds

                        if winner == seat:
                            total_wins += 1
                            wins_by_house[seat] += 1
                            if rounds < 10:
                                model_instant_wins += 1

                        # Mark current env slot temporarily unassigned (-1) before picking next balanced seat
                        eval_seat_of_env[env_i] = -1
                        eval_seat_of_env[env_i] = _select_next_balanced_seat(
                            games_by_house, eval_seat_of_env, p
                        )

        win_rate = total_wins / games_played if games_played > 0 else 0.0
        avg_rounds = total_rounds / games_played if games_played > 0 else 0.0
        instant_win_rate = model_instant_wins / games_played if games_played > 0 else 0.0

        win_rate_by_house = {
            env.house_ids[s]: (wins_by_house[s] / games_by_house[s] if games_by_house[s] > 0 else 0.0)
            for s in range(p)
        }
        games_by_house_map = {env.house_ids[s]: games_by_house[s] for s in range(p)}
        wins_by_house_map = {env.house_ids[s]: wins_by_house[s] for s in range(p)}

        return {
            "win_rate": float(win_rate),
            "win_rate_by_house": win_rate_by_house,
            "games_by_house": games_by_house_map,
            "wins_by_house": wins_by_house_map,
            "games_played": int(games_played),
            "avg_rounds": float(avg_rounds),
            "instant_win_rate": float(instant_win_rate),
        }
    finally:
        model.train(was_training)
        if opponent_model is not None:
            opponent_model.train(opp_was_training)


def evaluate_model_vs_random(
    model: AgotGraphPolicyValueNet,
    env_or_kwargs: Union[AgotVecEnv, dict[str, Any]],
    num_games: int,
    device: torch.device,
    deterministic: bool = False,
    opponent_model: Optional[AgotGraphPolicyValueNet] = None,
    seed: int = 12345,
) -> dict[str, Any]:
    """
    Evaluate `model` rotating fairly across all houses against random legal bots
    (or against `opponent_model` if provided).
    """
    if isinstance(env_or_kwargs, AgotVecEnv):
        return _run_evaluation_loop(
            model=model,
            env=env_or_kwargs,
            num_games=num_games,
            device=device,
            deterministic=deterministic,
            opponent_model=opponent_model,
            seed=seed,
        )

    env_kwargs = dict(env_or_kwargs)
    with AgotVecEnv(**env_kwargs) as env:
        return _run_evaluation_loop(
            model=model,
            env=env,
            num_games=num_games,
            device=device,
            deterministic=deterministic,
            opponent_model=opponent_model,
            seed=seed,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained AgotGraphPolicyValueNet checkpoint vs random or another checkpoint."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument(
        "--opponent-ckpt",
        type=str,
        default=None,
        help="Optional opponent .pt checkpoint (defaults to uniform random legal bot).",
    )
    parser.add_argument("--players", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    model, ckpt = build_model_from_checkpoint(args.checkpoint, device)
    ckpt_players = int(ckpt["config"]["player_count"])
    if ckpt_players != args.players:
        raise ValueError(
            f"Checkpoint was trained for {ckpt_players}P, but --players {args.players} was requested."
        )
    encoder_version = int(ckpt["config"].get("encoder_version", 1))

    opponent_model: Optional[AgotGraphPolicyValueNet] = None
    opp_label = "Random Legal Bot"
    if args.opponent_ckpt:
        opponent_model, opp_ckpt = build_model_from_checkpoint(args.opponent_ckpt, device)
        opp_players = int(opp_ckpt["config"]["player_count"])
        if opp_players != args.players:
            raise ValueError(
                f"Opponent checkpoint is {opp_players}P, expected {args.players}P."
            )
        opp_ev = int(opp_ckpt["config"].get("encoder_version", 1))
        encoder_version = max(encoder_version, opp_ev)
        opp_label = str(Path(args.opponent_ckpt).name)

    t0 = time.perf_counter()
    results = evaluate_model_vs_random(
        model=model,
        env_or_kwargs={
            "player_count": args.players,
            "num_workers": args.workers,
            "envs_per_worker": args.envs_per_worker,
            "seed": args.seed,
            "encoder_version": encoder_version,
        },
        num_games=args.games,
        device=device,
        deterministic=args.deterministic,
        opponent_model=opponent_model,
        seed=args.seed,
    )
    elapsed = time.perf_counter() - t0

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Checkpoint       : {args.checkpoint} (encoder v{encoder_version})")
    print(f"Opponent         : {opp_label}")
    print(f"Mode / Device    : {'deterministic' if args.deterministic else 'stochastic'} | {device}")
    print(f"Games Played     : {results['games_played']} ({elapsed:.2f} s)")
    print(f"Overall Win Rate : {results['win_rate'] * 100.0:.2f}% (random baseline: {100.0 / args.players:.2f}%)")
    print(f"Instant 7C Rate  : {results['instant_win_rate'] * 100.0:.2f}% (<10 rounds)")
    print(f"Avg Rounds/Game  : {results['avg_rounds']:.2f}")
    print("Win Rate by House:")
    for house_id, wr in results["win_rate_by_house"].items():
        w = results["wins_by_house"][house_id]
        g = results["games_by_house"][house_id]
        print(f"  - {house_id.ljust(11)} : {wr * 100.0:5.1f}% ({w}/{g})")


if __name__ == "__main__":
    main()
