from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import AgotVecEnv, StepBatch
from model import AgotGraphPolicyValueNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end verification and throughput benchmark for AgotVecEnv + GraphPolicyValueNet."
    )
    parser.add_argument("--players", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--target-games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-batch-steps",
        type=int,
        default=0,
        help="Optional safety cap on vectorized step iterations (0 = auto).",
    )
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device ('auto', 'cpu', 'cuda', etc.).",
    )
    return parser.parse_args()


def validate_batch(batch: StepBatch, env: AgotVecEnv, context: str) -> None:
    n = env.total_envs
    r = env.num_regions
    fr = env.region_feat_dim
    fg = env.global_feat_dim
    a = env.action_dim
    p = env.player_count

    assert batch.region_obs.shape == (n, r, fr), f"{context}: region_obs shape {batch.region_obs.shape}"
    assert batch.region_obs.dtype == np.float32, f"{context}: region_obs dtype {batch.region_obs.dtype}"
    assert batch.global_obs.shape == (n, fg), f"{context}: global_obs shape {batch.global_obs.shape}"
    assert batch.global_obs.dtype == np.float32, f"{context}: global_obs dtype {batch.global_obs.dtype}"
    assert batch.action_mask.shape == (n, a), f"{context}: action_mask shape {batch.action_mask.shape}"
    assert batch.action_mask.dtype == np.uint8, f"{context}: action_mask dtype {batch.action_mask.dtype}"
    assert batch.current_player.shape == (n,), f"{context}: current_player shape {batch.current_player.shape}"
    assert batch.dones.shape == (n,), f"{context}: dones shape {batch.dones.shape}"
    assert batch.terminal_rewards.shape == (n, p), f"{context}: terminal_rewards shape {batch.terminal_rewards.shape}"
    assert batch.winners.shape == (n,), f"{context}: winners shape {batch.winners.shape}"
    assert batch.rounds.shape == (n,), f"{context}: rounds shape {batch.rounds.shape}"
    assert batch.episode_steps.shape == (n,), f"{context}: episode_steps shape {batch.episode_steps.shape}"

    if not np.isfinite(batch.region_obs).all():
        raise AssertionError(f"{context}: NaN/Inf detected in region_obs")
    if not np.isfinite(batch.global_obs).all():
        raise AssertionError(f"{context}: NaN/Inf detected in global_obs")

    mask_sums = batch.action_mask.sum(axis=1)
    if not (mask_sums >= 1).all():
        bad = np.flatnonzero(mask_sums < 1).tolist()
        raise AssertionError(f"{context}: action_mask has 0 legal actions at env indices {bad}")

    cp = batch.current_player
    if not ((cp >= 0) & (cp < p)).all():
        raise AssertionError(f"{context}: invalid current_player values {cp.tolist()}")

    if batch.dones.any():
        done_indices = np.flatnonzero(batch.dones)
        for idx in done_indices:
            rew = batch.terminal_rewards[idx]
            if not np.isfinite(rew).all():
                raise AssertionError(f"{context}: non-finite terminal_rewards at env {idx}: {rew}")
            rew_sum = float(rew.sum())
            if abs(rew_sum) > 1e-4:
                raise AssertionError(
                    f"{context}: terminal_rewards sum={rew_sum:.6f} != 0 at env {idx}: {rew.tolist()}"
                )
            winner = int(batch.winners[idx])
            if winner < 0 or winner >= p:
                raise AssertionError(
                    f"{context}: invalid winner={winner} at done env {idx}"
                )


def sample_uniform_legal_actions(action_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scores = rng.uniform(1e-6, 1.0, size=action_mask.shape) * action_mask
    actions = scores.argmax(axis=1)
    if not (action_mask[np.arange(action_mask.shape[0]), actions] > 0).all():
        raise AssertionError("Sampled an illegal action despite non-empty mask")
    return actions


def run_pytorch_smoke_test(
    env: AgotVecEnv,
    batch: StepBatch,
    args: argparse.Namespace,
) -> None:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    net = AgotGraphPolicyValueNet(
        num_regions=env.num_regions,
        region_feat_dim=env.region_feat_dim,
        global_feat_dim=env.global_feat_dim,
        action_dim=env.action_dim,
        player_count=env.player_count,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        adjacency=env.adjacency,
    ).to(device)

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    region_t = torch.from_numpy(batch.region_obs).to(device)
    global_t = torch.from_numpy(batch.global_obs).to(device)
    mask_t = torch.from_numpy(batch.action_mask).to(device)
    cp_t = torch.from_numpy(batch.current_player).to(device)

    # Forward + act checks
    actions, log_probs, entropy, values = net.act(region_t, global_t, mask_t, deterministic=False)
    det_actions, _, _, _ = net.act(region_t, global_t, mask_t, deterministic=True)

    b = env.total_envs
    assert actions.shape == (b,) and actions.dtype == torch.int64
    assert det_actions.shape == (b,)
    assert log_probs.shape == (b,)
    assert entropy.shape == (b,)
    assert values.shape == (b, env.player_count)
    assert torch.isfinite(log_probs).all()
    assert torch.isfinite(entropy).all() and (entropy >= -1e-6).all()
    assert torch.isfinite(values).all() and (values >= -1.0001).all() and (values <= 1.0001).all()

    sampled_valid = mask_t.gather(1, actions.unsqueeze(1)).squeeze(1) > 0
    det_valid = mask_t.gather(1, det_actions.unsqueeze(1)).squeeze(1) > 0
    assert sampled_valid.all(), "Model sampled an illegal stochastic action"
    assert det_valid.all(), "Model chose an illegal deterministic action"

    # Evaluate actions consistency check (Maskable PPO contract)
    eval_lp, eval_ent, eval_val = net.evaluate_actions(region_t, global_t, mask_t, actions)
    assert torch.allclose(eval_lp, log_probs, atol=1e-5)
    assert torch.allclose(eval_ent, entropy, atol=1e-5)
    assert torch.allclose(eval_val, values, atol=1e-5)

    acting_val = net.get_acting_value(eval_val, cp_t)
    assert acting_val.shape == (b,)
    assert torch.isfinite(acting_val).all()

    # Backward + optimizer step smoke test
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    optimizer.zero_grad(set_to_none=True)

    advantages = torch.ones_like(acting_val) - acting_val.detach()
    policy_loss = -(eval_lp * advantages).mean()
    value_loss = (eval_val ** 2).mean()
    entropy_bonus = -0.01 * eval_ent.mean()
    loss = policy_loss + 0.5 * value_loss + entropy_bonus

    loss.backward()

    grad_sq_sum = 0.0
    for name, param in net.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                raise AssertionError(f"Missing gradient for parameter '{name}'")
            if not torch.isfinite(param.grad).all():
                raise AssertionError(f"Non-finite gradient in parameter '{name}'")
            grad_sq_sum += float(param.grad.detach().pow(2).sum().item())

    grad_norm = math.sqrt(grad_sq_sum)
    if not (math.isfinite(grad_norm) and grad_norm > 0.0):
        raise AssertionError(f"Unexpected grad_norm={grad_norm}")

    optimizer.step()
    for name, param in net.named_parameters():
        if not torch.isfinite(param).all():
            raise AssertionError(f"Non-finite parameter after optimizer.step(): '{name}'")

    print("\n================ PYTORCH SMOKE TEST ================")
    print(f"Device            : {device}")
    print(f"Model Parameters  : {total_params:,} (trainable: {trainable_params:,})")
    print(f"Batch Shapes      : region={tuple(region_t.shape)}, global={tuple(global_t.shape)}, mask={tuple(mask_t.shape)}")
    print(f"Sampled Entropy   : {float(entropy.mean().item()):.4f}")
    print(f"Dummy PPO Loss    : {float(loss.item()):.6f}")
    print(f"Total Grad L2Norm : {grad_norm:.6f}")
    print("Smoke Test Status : PASSED")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    print(
        f"[AGoT Python VecEnv Test] Spawning {args.workers} workers x {args.envs_per_worker} envs "
        f"= {args.workers * args.envs_per_worker} parallel envs ({args.players}P, target_games={args.target_games})..."
    )

    with AgotVecEnv(
        player_count=args.players,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
    ) as env:
        # 1. Verify metadata & adjacency shape
        assert env.player_count == args.players
        assert env.total_envs == args.workers * args.envs_per_worker
        assert env.num_regions > 0
        assert env.region_feat_dim > 0
        assert env.global_feat_dim > 0
        assert env.action_dim >= 15 + env.num_regions
        assert env.adjacency.shape == (env.num_regions, env.num_regions)
        assert env.adjacency.dtype == np.float32
        assert np.isfinite(env.adjacency).all()
        assert len(env.region_ids) == env.num_regions
        assert len(env.house_ids) == env.player_count

        print(
            f"[Metadata] R={env.num_regions}, F_r={env.region_feat_dim}, "
            f"F_g={env.global_feat_dim}, A={env.action_dim}, houses={env.house_ids}"
        )

        # 2. Initial reset and validation
        batch = env.reset()
        validate_batch(batch, env, "reset")

        # 3. Rollout benchmark with strict per-step assertions
        max_batch_steps = (
            args.max_batch_steps
            if args.max_batch_steps > 0
            else max(10000, args.target_games * 1000)
        )
        completed_games = 0
        total_env_steps = 0
        total_finished_steps = 0
        total_finished_rounds = 0
        wins_by_house = [0] * env.player_count
        local_ep_steps = np.zeros(env.total_envs, dtype=np.int64)

        t0 = time.perf_counter()
        batch_step_count = 0

        while completed_games < args.target_games:
            if batch_step_count >= max_batch_steps:
                raise RuntimeError(
                    f"Reached max_batch_steps={max_batch_steps} with only "
                    f"{completed_games}/{args.target_games} completed games"
                )

            prev_rounds = batch.rounds.copy()
            actions = sample_uniform_legal_actions(batch.action_mask, rng)
            batch = env.step(actions)
            batch_step_count += 1
            total_env_steps += env.total_envs
            local_ep_steps += 1

            validate_batch(batch, env, f"step={batch_step_count}")

            if batch.dones.any():
                for idx in np.flatnonzero(batch.dones):
                    completed_games += 1
                    wins_by_house[int(batch.winners[idx])] += 1
                    total_finished_steps += int(local_ep_steps[idx])
                    total_finished_rounds += int(max(batch.rounds[idx], prev_rounds[idx]))
                    local_ep_steps[idx] = 0

        elapsed = time.perf_counter() - t0
        steps_per_sec = total_env_steps / elapsed
        games_per_sec = completed_games / elapsed

        print("\n================ MULTI-WORKER BENCHMARK ================")
        print(f"Workers x Envs    : {args.workers} x {args.envs_per_worker} = {env.total_envs}")
        print(f"Completed Games   : {completed_games} (target={args.target_games})")
        print(f"Total Env Steps   : {total_env_steps:,} ({batch_step_count:,} vectorized steps)")
        print(f"Elapsed Time      : {elapsed:.2f} s")
        print(f"Throughput        : {games_per_sec:.2f} games/sec | {steps_per_sec:,.0f} steps/sec")
        print(f"Avg Steps/Game    : {total_finished_steps / completed_games:.1f}")
        print(f"Avg Rounds/Game   : {total_finished_rounds / completed_games:.2f}")
        print("Win Rate by House :")
        for house_idx, house_id in enumerate(env.house_ids):
            cnt = wins_by_house[house_idx]
            pct = (cnt / completed_games) * 100.0
            print(f"  - [{house_idx}] {house_id.ljust(11)} : {cnt:4d} ({pct:5.1f}%)")

        # Selective reset sanity check + fresh batch for model smoke test
        partial_batch = env.reset(env_indices=[0])
        validate_batch(partial_batch, env, "partial_reset([0])")

        fresh_batch = env.reset()
        validate_batch(fresh_batch, env, "final_reset")

        # 5. PyTorch model forward + backward smoke test on real observation batch
        run_pytorch_smoke_test(env, fresh_batch, args)


if __name__ == "__main__":
    main()
