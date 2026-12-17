from __future__ import annotations

import argparse
from collections import deque
import contextlib
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import AgotVecEnv
from eval_bot import (
    evaluate_model_vs_random,
    load_checkpoint,
    resolve_device,
    sample_uniform_legal_actions,
)
from eval_tournament import evaluate_matchup
from heuristic_bot import select_heuristic_actions
from macro_defense_bot import select_macro_defense_actions
from model import AgotGraphPolicyValueNet

_MODE_SELF_PLAY = 0
_MODE_RANDOM = 1
_MODE_SNAPSHOT = 2
_MODE_HEURISTIC = 3
_MODE_MACRO = 4


@dataclass
class SnapshotEntry:
    update: int
    state_dict: dict[str, torch.Tensor]
    games: int = 0
    learner_wins: int = 0


class SnapshotPool:
    """Rolling pool of frozen historical policy checkpoints with PFSP sampling."""

    def __init__(self, max_size: int = 20) -> None:
        self.entries: deque[SnapshotEntry] = deque(maxlen=max(1, max_size))

    def __len__(self) -> int:
        return len(self.entries)

    def push(self, update: int, model: AgotGraphPolicyValueNet) -> None:
        cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.entries.append(SnapshotEntry(update=update, state_dict=cpu_sd))

    def sample(self, rng: np.random.Generator) -> Optional[SnapshotEntry]:
        if not self.entries:
            return None
        weights = np.empty(len(self.entries), dtype=np.float64)
        for idx, entry in enumerate(self.entries):
            wr = 0.5 if entry.games == 0 else (entry.learner_wins / entry.games)
            weights[idx] = ((1.0 - wr) ** 1.5) + 0.05
        probs = weights / weights.sum()
        chosen = int(rng.choice(len(self.entries), p=probs))
        return self.entries[chosen]


def _use_bf16(device: torch.device, use_amp: bool) -> bool:
    return bool(
        use_amp
        and device.type == "cuda"
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )


def _make_grad_scaler(device: torch.device, use_amp: bool) -> Any:
    # BF16 has FP32 exponent range and does not require GradScaler (avoids FP16 overflow NaNs)
    enabled = bool(use_amp and device.type == "cuda" and not _use_bf16(device, use_amp))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _amp_autocast(device: torch.device, use_amp: bool) -> Any:
    if not (use_amp and device.type == "cuda"):
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if _use_bf16(device, use_amp) else torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=dtype, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def compute_multi_agent_gae(
    values: np.ndarray,
    dones: np.ndarray,
    terminal_rewards: np.ndarray,
    current_player: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Multi-Agent Generalized Advantage Estimation across all P houses.

    Args:
        values: (T, N, P) critic predictions at each rollout step.
        dones: (T, N) episode termination flags.
        terminal_rewards: (T, N, P) terminal reward vectors (0 on non-terminal steps).
        current_player: (T, N) acting house index at each step.
        last_values: (N, P) critic bootstrap prediction after step T-1.
        gamma: discount factor.
        gae_lambda: GAE lambda smoothing factor.

    Returns:
        returns: (T, N, P) target returns for all P value heads.
        advantages: (T, N) acting-player GAE advantages.
    """
    t_steps, n_envs, n_players = values.shape
    returns = np.empty_like(values, dtype=np.float32)
    advantages = np.empty((t_steps, n_envs), dtype=np.float32)
    last_gae = np.zeros((n_envs, n_players), dtype=np.float32)
    env_idx = np.arange(n_envs, dtype=np.int64)

    for t in range(t_steps - 1, -1, -1):
        next_v = last_values if t == t_steps - 1 else values[t + 1]
        non_terminal = (1.0 - dones[t].astype(np.float32))[:, None]
        delta = terminal_rewards[t] + gamma * non_terminal * next_v - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        returns[t] = last_gae + values[t]
        advantages[t] = last_gae[env_idx, current_player[t]]

    return returns, advantages


def ppo_update(
    model: AgotGraphPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    region_obs: np.ndarray,
    global_obs: np.ndarray,
    action_mask: np.ndarray,
    actions: np.ndarray,
    old_log_probs: np.ndarray,
    old_values: np.ndarray,
    returns: np.ndarray,
    advantages: np.ndarray,
    is_learner: np.ndarray,
    update_epochs: int,
    minibatch_size: int,
    clip_coef: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    rng: np.random.Generator,
    target_kl: Optional[float] = None,
) -> dict[str, float]:
    """Perform Maskable PPO minibatch SGD epochs over collected rollout arrays."""
    t_steps, n_envs = actions.shape
    total_batch = t_steps * n_envs

    b_region = region_obs.reshape(total_batch, *region_obs.shape[2:])
    b_global = global_obs.reshape(total_batch, global_obs.shape[-1])
    b_mask = action_mask.reshape(total_batch, action_mask.shape[-1])
    b_actions = actions.reshape(total_batch)
    b_old_lp = old_log_probs.reshape(total_batch)
    b_old_vals = old_values.reshape(total_batch, -1)
    b_returns = returns.reshape(total_batch, -1)
    b_adv = advantages.reshape(total_batch).astype(np.float32, copy=True)
    b_learner = is_learner.reshape(total_batch)

    learner_count = int(b_learner.sum())
    if learner_count > 1:
        learner_adv = b_adv[b_learner]
        b_adv = (b_adv - float(learner_adv.mean())) / (float(learner_adv.std()) + 1e-8)
    elif learner_count == 1:
        b_adv = b_adv - float(b_adv[b_learner].mean())

    y_true = b_returns.reshape(-1)
    y_pred = b_old_vals.reshape(-1)
    var_y = float(np.var(y_true))
    explained_var = 1.0 - float(np.var(y_true - y_pred)) / var_y if var_y > 1e-8 else 0.0

    mb_size = min(minibatch_size, total_batch)
    non_blocking = device.type == "cuda"

    pg_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []
    approx_kls: list[float] = []
    clipfracs: list[float] = []
    grad_norms: list[float] = []

    model.train()
    for _ in range(update_epochs):
        perm = rng.permutation(total_batch)
        epoch_kls: list[float] = []
        for start in range(0, total_batch, mb_size):
            mb_idx = perm[start : start + mb_size]

            mb_region = torch.from_numpy(b_region[mb_idx]).to(device, non_blocking=non_blocking)
            mb_global = torch.from_numpy(b_global[mb_idx]).to(device, non_blocking=non_blocking)
            mb_mask = torch.from_numpy(b_mask[mb_idx]).to(device, non_blocking=non_blocking)
            mb_act = torch.from_numpy(b_actions[mb_idx]).to(device, non_blocking=non_blocking)
            mb_old_lp_t = torch.from_numpy(b_old_lp[mb_idx]).to(device, non_blocking=non_blocking)
            mb_ret_t = torch.from_numpy(b_returns[mb_idx]).to(device, non_blocking=non_blocking)
            mb_adv_t = torch.from_numpy(b_adv[mb_idx]).to(device, non_blocking=non_blocking)
            mb_learn_t = torch.from_numpy(b_learner[mb_idx]).to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)

            with _amp_autocast(device, use_amp):
                new_lp, entropy, new_values = model.evaluate_actions(
                    mb_region, mb_global, mb_mask, mb_act
                )
                value_loss = 0.5 * ((new_values - mb_ret_t) ** 2).mean()

                if mb_learn_t.any():
                    lp_new = new_lp[mb_learn_t]
                    lp_old = mb_old_lp_t[mb_learn_t]
                    adv_sel = mb_adv_t[mb_learn_t]
                    ent_sel = entropy[mb_learn_t]

                    log_ratio = lp_new - lp_old
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()

                    pg_loss1 = -adv_sel * ratio
                    pg_loss2 = -adv_sel * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    policy_loss = torch.max(pg_loss1, pg_loss2).mean()
                    entropy_loss = ent_sel.mean()
                else:
                    policy_loss = new_values.sum() * 0.0
                    entropy_loss = new_values.sum() * 0.0
                    approx_kl = torch.tensor(0.0, device=device)
                    clipfrac = torch.tensor(0.0, device=device)

                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            kl_val = float(approx_kl.detach().item())
            pg_losses.append(float(policy_loss.detach().item()))
            v_losses.append(float(value_loss.detach().item()))
            entropies.append(float(entropy_loss.detach().item()))
            approx_kls.append(kl_val)
            epoch_kls.append(kl_val)
            clipfracs.append(float(clipfrac.detach().item()))
            grad_norms.append(float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm))

        if target_kl is not None and target_kl > 0.0 and epoch_kls:
            if float(np.mean(epoch_kls)) > 1.5 * target_kl:
                break

    return {
        "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "explained_variance": float(explained_var),
    }


def compute_scheduled_lr(
    base_lr: float,
    progress: float,
    schedule: str,
    min_lr_ratio: float = 0.05,
) -> float:
    p = min(1.0, max(0.0, progress))
    min_lr = base_lr * min_lr_ratio
    if schedule == "constant":
        return base_lr
    if schedule == "linear":
        return base_lr - (base_lr - min_lr) * p
    if schedule == "cosine":
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))
    raise ValueError(f"Unsupported lr schedule '{schedule}'")


def compute_shaping_coef(base_coef: float, progress: float, anneal_frac: float) -> float:
    """Linearly anneal exploration shaping coefficient to 0.0 over anneal_frac of training."""
    if base_coef == 0.0 or anneal_frac <= 0.0:
        return 0.0
    return float(base_coef * max(0.0, 1.0 - max(0.0, progress) / anneal_frac))


def save_checkpoint(
    path: Path,
    model: AgotGraphPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    config: dict[str, Any],
    total_steps: int,
    update: int,
    best_eval_wr: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config,
        "total_steps": int(total_steps),
        "update": int(update),
        "best_eval_wr": float(best_eval_wr),
    }
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Maskable PPO + Self-Play + PFSP trainer for Swords & Ravens."
    )
    parser.add_argument("--players", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument("--encoder-version", type=int, default=2, choices=[1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)

    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--update-epochs", type=int, default=4)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "constant"],
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.9995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--shaping-coef", type=float, default=0.015)
    parser.add_argument("--shaping-anneal-frac", type=float, default=0.15)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.025)

    parser.add_argument("--self-play-frac", type=float, default=0.5)
    parser.add_argument("--random-opp-frac", type=float, default=0.25)
    parser.add_argument("--heur-opp-frac", type=float, default=0.0)
    parser.add_argument("--macro-opp-frac", type=float, default=0.15)
    parser.add_argument("--snapshot-interval", type=int, default=10)
    parser.add_argument("--snapshot-pool-size", type=int, default=20)
    parser.add_argument("--seed-pool", type=str, default=None)

    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=30)
    parser.add_argument("--eval-deterministic", action="store_true")
    parser.add_argument("--eval-heuristic", action="store_true")
    parser.add_argument("--eval-macro", action="store_true")

    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--save-dir", type=str, default="ai-training/checkpoints/3p_ppo")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-weights", type=str, default=None)

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _assign_env_modes(
    total_envs: int,
    player_count: int,
    self_play_frac: float,
    random_opp_frac: float,
    heur_opp_frac: float = 0.0,
    macro_opp_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    fracs = (self_play_frac, random_opp_frac, heur_opp_frac, macro_opp_frac)
    if any(f < 0.0 for f in fracs) or sum(fracs) > 1.0 + 1e-6:
        raise ValueError(
            f"Opponent fractions self={self_play_frac}, random={random_opp_frac}, "
            f"heur={heur_opp_frac}, macro={macro_opp_frac} must each be >= 0 and sum to <= 1"
        )

    n_self = min(total_envs, max(0, int(round(total_envs * self_play_frac))))
    rem = total_envs - n_self
    n_rand = min(rem, max(0, int(round(total_envs * random_opp_frac))))
    rem -= n_rand
    n_heur = min(rem, max(0, int(round(total_envs * heur_opp_frac))))
    rem -= n_heur
    n_macro = min(rem, max(0, int(round(total_envs * macro_opp_frac))))

    env_modes = np.full(total_envs, _MODE_SNAPSHOT, dtype=np.int64)
    idx = 0
    env_modes[idx : idx + n_self] = _MODE_SELF_PLAY
    idx += n_self
    env_modes[idx : idx + n_rand] = _MODE_RANDOM
    idx += n_rand
    env_modes[idx : idx + n_heur] = _MODE_HEURISTIC
    idx += n_heur
    env_modes[idx : idx + n_macro] = _MODE_MACRO

    learner_seat = np.array([i % player_count for i in range(total_envs)], dtype=np.int64)
    return env_modes, learner_seat


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    rng = np.random.default_rng(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.csv"

    print(
        f"[AGoT PPO] Starting training: players={args.players}, encoder=v{args.encoder_version}, "
        f"workers={args.workers}x{args.envs_per_worker}, gamma={args.gamma}, "
        f"shaping={args.shaping_coef} (anneal={args.shaping_anneal_frac}), "
        f"device={device}, amp={use_amp}, save_dir={save_dir}"
    )

    with AgotVecEnv(
        player_count=args.players,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
        encoder_version=args.encoder_version,
    ) as env:
        model = AgotGraphPolicyValueNet(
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

        snapshot_model = AgotGraphPolicyValueNet(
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
        snapshot_model.eval()
        for p in snapshot_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            eps=1e-5,
            weight_decay=args.weight_decay,
        )
        scaler = _make_grad_scaler(device, use_amp)

        model_config: dict[str, Any] = {
            "encoder_version": env.encoder_version,
            "num_regions": env.num_regions,
            "region_feat_dim": env.region_feat_dim,
            "global_feat_dim": env.global_feat_dim,
            "action_dim": env.action_dim,
            "player_count": env.player_count,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "adjacency": env.adjacency.tolist(),
        }

        global_step = 0
        start_update = 0
        best_eval_wr = -1.0
        snapshot_pool = SnapshotPool(max_size=args.snapshot_pool_size)

        if args.init_weights is not None and args.resume is None:
            init_ckpt = load_checkpoint(args.init_weights, map_location=device)
            init_cfg = init_ckpt["config"]
            if int(init_cfg.get("encoder_version", 1)) != int(model_config["encoder_version"]):
                raise ValueError(
                    f"Init weights mismatch for 'encoder_version': "
                    f"ckpt={init_cfg.get('encoder_version', 1)} vs env={model_config['encoder_version']}"
                )
            for key in ("num_regions", "region_feat_dim", "global_feat_dim", "action_dim", "player_count"):
                if int(init_cfg[key]) != int(model_config[key]):
                    raise ValueError(
                        f"Init weights mismatch for '{key}': ckpt={init_cfg[key]} vs env={model_config[key]}"
                    )
            model.load_state_dict(init_ckpt["model_state_dict"])
            snapshot_pool.push(0, model)
            print(f"[InitWeights] Loaded model weights from {args.init_weights} (fresh optimizer & LR schedule)")

        if args.seed_pool:
            for idx_p, raw_p in enumerate(args.seed_pool.split(",")):
                p_str = raw_p.strip()
                if not p_str or not Path(p_str).exists():
                    continue
                s_ckpt = load_checkpoint(p_str, map_location="cpu")
                cpu_sd = {k: v.detach().cpu().clone() for k, v in s_ckpt["model_state_dict"].items()}
                snapshot_pool.entries.append(SnapshotEntry(update=-(idx_p + 1), state_dict=cpu_sd))
            print(f"[SeedPool] Pre-seeded PFSP pool with {len(snapshot_pool)} snapshots")

        if args.resume is not None:
            ckpt = load_checkpoint(args.resume, map_location=device)
            ckpt_cfg = ckpt["config"]
            if int(ckpt_cfg.get("encoder_version", 1)) != int(model_config["encoder_version"]):
                raise ValueError(
                    f"Checkpoint mismatch for 'encoder_version': "
                    f"ckpt={ckpt_cfg.get('encoder_version', 1)} vs env={model_config['encoder_version']}"
                )
            for key in ("num_regions", "region_feat_dim", "global_feat_dim", "action_dim", "player_count"):
                if int(ckpt_cfg[key]) != int(model_config[key]):
                    raise ValueError(
                        f"Checkpoint mismatch for '{key}': ckpt={ckpt_cfg[key]} vs env={model_config[key]}"
                    )
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt and use_amp:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            global_step = int(ckpt.get("total_steps", 0))
            start_update = int(ckpt.get("update", 0))
            best_eval_wr = float(ckpt.get("best_eval_wr", -1.0))
            snapshot_pool.push(start_update, model)
            print(
                f"[Resume] Loaded {args.resume} (update={start_update}, steps={global_step:,}, best_wr={best_eval_wr:.3f})"
            )

        n_envs = env.total_envs
        t_rollout = args.rollout_steps
        steps_per_update = t_rollout * n_envs
        total_updates = max(start_update + 1, math.ceil(args.total_steps / steps_per_update))

        env_modes, learner_seat = _assign_env_modes(
            n_envs,
            env.player_count,
            args.self_play_frac,
            args.random_opp_frac,
            args.heur_opp_frac,
            args.macro_opp_frac,
        )
        n_self = int((env_modes == _MODE_SELF_PLAY).sum())
        n_rand = int((env_modes == _MODE_RANDOM).sum())
        n_heur = int((env_modes == _MODE_HEURISTIC).sum())
        n_macro = int((env_modes == _MODE_MACRO).sum())
        n_snap = int((env_modes == _MODE_SNAPSHOT).sum())
        param_count = sum(p.numel() for p in model.parameters())
        print(
            f"[Config] Params={param_count:,} | Envs={n_envs} "
            f"(self={n_self}, random={n_rand}, heur={n_heur}, macro={n_macro}, snapshot={n_snap}) | "
            f"Batch/Update={steps_per_update:,} | TargetUpdates={total_updates}"
        )

        # Rollout storage buffers on CPU
        buf_region = np.empty(
            (t_rollout, n_envs, env.num_regions, env.region_feat_dim), dtype=np.float32
        )
        buf_global = np.empty((t_rollout, n_envs, env.global_feat_dim), dtype=np.float32)
        buf_mask = np.empty((t_rollout, n_envs, env.action_dim), dtype=np.uint8)
        buf_actions = np.empty((t_rollout, n_envs), dtype=np.int64)
        buf_log_probs = np.empty((t_rollout, n_envs), dtype=np.float32)
        buf_values = np.empty((t_rollout, n_envs, env.player_count), dtype=np.float32)
        buf_cp = np.empty((t_rollout, n_envs), dtype=np.int64)
        buf_dones = np.empty((t_rollout, n_envs), dtype=np.bool_)
        buf_rewards = np.empty((t_rollout, n_envs, env.player_count), dtype=np.float32)
        buf_shaping_rewards = np.empty((t_rollout, n_envs, env.player_count), dtype=np.float32)
        buf_is_learner = np.empty((t_rollout, n_envs), dtype=np.bool_)

        csv_need_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
        csv_file = open(metrics_path, mode="a", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        if csv_need_header:
            csv_writer.writerow(
                [
                    "update",
                    "total_steps",
                    "fps",
                    "games_completed",
                    "ep_len_mean",
                    "policy_loss",
                    "value_loss",
                    "entropy",
                    "approx_kl",
                    "clipfrac",
                    "grad_norm",
                    "explained_variance",
                    "lr",
                    "shaping_coef",
                    "eval_win_rate",
                    "eval_instant_win_rate",
                    "eval_heur_win_rate",
                    "eval_heur_instant_win_rate",
                    "eval_macro_win_rate",
                    "eval_macro_instant_win_rate",
                ]
            )
            csv_file.flush()

        batch = env.reset()
        ep_len_tracker = np.zeros(n_envs, dtype=np.int64)
        completed_ep_lens: deque[int] = deque(maxlen=100)
        total_games_completed = 0
        current_update = start_update

        try:
            for update in range(start_update + 1, total_updates + 1):
                current_update = update
                t_update_start = time.perf_counter()

                progress = global_step / max(1, args.total_steps)
                current_lr = compute_scheduled_lr(args.lr, progress, args.lr_schedule)
                current_shaping_coef = compute_shaping_coef(
                    args.shaping_coef, progress, args.shaping_anneal_frac
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                active_snapshot = snapshot_pool.sample(rng)
                if active_snapshot is not None:
                    snapshot_model.load_state_dict(active_snapshot.state_dict)

                model.eval()
                with torch.no_grad():
                    for step in range(t_rollout):
                        buf_region[step] = batch.region_obs
                        buf_global[step] = batch.global_obs
                        buf_mask[step] = batch.action_mask
                        buf_cp[step] = batch.current_player

                        # Compute learner actions, log_probs, and ALL-house values across all N envs
                        reg_t = torch.from_numpy(batch.region_obs).to(device)
                        glob_t = torch.from_numpy(batch.global_obs).to(device)
                        mask_t = torch.from_numpy(batch.action_mask).to(device)
                        with _amp_autocast(device, use_amp):
                            act_t, lp_t, _, val_t = model.act(reg_t, glob_t, mask_t, deterministic=False)

                        actions = act_t.cpu().numpy().astype(np.int64, copy=False)
                        log_probs = lp_t.cpu().numpy().astype(np.float32, copy=False)
                        values = val_t.cpu().numpy().astype(np.float32, copy=False)

                        is_self = env_modes == _MODE_SELF_PLAY
                        is_rand_opp = (env_modes == _MODE_RANDOM) & (batch.current_player != learner_seat)
                        is_heur_opp = (env_modes == _MODE_HEURISTIC) & (batch.current_player != learner_seat)
                        is_macro_opp = (env_modes == _MODE_MACRO) & (batch.current_player != learner_seat)
                        if active_snapshot is None:
                            is_snap_opp = np.zeros(n_envs, dtype=np.bool_)
                        else:
                            is_snap_opp = (env_modes == _MODE_SNAPSHOT) & (
                                batch.current_player != learner_seat
                            )

                        step_is_learner = (
                            is_self
                            | (~is_rand_opp & ~is_heur_opp & ~is_macro_opp & ~is_snap_opp)
                        )

                        if is_rand_opp.any():
                            r_idx = np.flatnonzero(is_rand_opp)
                            actions[r_idx] = sample_uniform_legal_actions(
                                batch.action_mask[r_idx], rng
                            )
                            log_probs[r_idx] = 0.0

                        if is_heur_opp.any():
                            h_idx = np.flatnonzero(is_heur_opp)
                            actions[h_idx] = select_heuristic_actions(
                                region_obs=batch.region_obs[h_idx],
                                global_obs=batch.global_obs[h_idx],
                                action_mask=batch.action_mask[h_idx],
                                current_player=batch.current_player[h_idx],
                                player_count=env.player_count,
                                rng=rng,
                                adjacency=env.adjacency,
                            )
                            log_probs[h_idx] = 0.0

                        if is_macro_opp.any():
                            m_idx = np.flatnonzero(is_macro_opp)
                            actions[m_idx] = select_macro_defense_actions(
                                region_obs=batch.region_obs[m_idx],
                                global_obs=batch.global_obs[m_idx],
                                action_mask=batch.action_mask[m_idx],
                                current_player=batch.current_player[m_idx],
                                player_count=env.player_count,
                                rng=rng,
                                adjacency=env.adjacency,
                            )
                            log_probs[m_idx] = 0.0

                        if is_snap_opp.any():
                            s_idx = np.flatnonzero(is_snap_opp)
                            s_reg = torch.from_numpy(batch.region_obs[s_idx]).to(device)
                            s_glob = torch.from_numpy(batch.global_obs[s_idx]).to(device)
                            s_mask = torch.from_numpy(batch.action_mask[s_idx]).to(device)
                            with _amp_autocast(device, use_amp):
                                s_act_t, _, _, _ = snapshot_model.act(
                                    s_reg, s_glob, s_mask, deterministic=False
                                )
                            actions[s_idx] = s_act_t.cpu().numpy().astype(np.int64, copy=False)
                            log_probs[s_idx] = 0.0

                        buf_actions[step] = actions
                        buf_log_probs[step] = log_probs
                        buf_values[step] = values
                        buf_is_learner[step] = step_is_learner

                        batch = env.step(actions)
                        global_step += n_envs
                        ep_len_tracker += 1

                        buf_dones[step] = batch.dones
                        buf_rewards[step] = batch.terminal_rewards
                        buf_shaping_rewards[step] = batch.shaping_rewards

                        if batch.dones.any():
                            for env_i in np.flatnonzero(batch.dones):
                                total_games_completed += 1
                                completed_ep_lens.append(int(ep_len_tracker[env_i]))
                                ep_len_tracker[env_i] = 0

                                if env_modes[env_i] == _MODE_SNAPSHOT and active_snapshot is not None:
                                    active_snapshot.games += 1
                                    if int(batch.winners[env_i]) == int(learner_seat[env_i]):
                                        active_snapshot.learner_wins += 1

                                if env_modes[env_i] != _MODE_SELF_PLAY:
                                    learner_seat[env_i] = (learner_seat[env_i] + 1) % env.player_count

                    # Bootstrap last state value for GAE
                    last_reg_t = torch.from_numpy(batch.region_obs).to(device)
                    last_glob_t = torch.from_numpy(batch.global_obs).to(device)
                    with _amp_autocast(device, use_amp):
                        _, last_val_t = model(last_reg_t, last_glob_t, action_mask=None)
                    last_values = last_val_t.cpu().numpy().astype(np.float32, copy=False)

                step_rewards = buf_rewards + np.float32(current_shaping_coef) * buf_shaping_rewards
                returns, advantages = compute_multi_agent_gae(
                    values=buf_values,
                    dones=buf_dones,
                    terminal_rewards=step_rewards,
                    current_player=buf_cp,
                    last_values=last_values,
                    gamma=args.gamma,
                    gae_lambda=args.gae_lambda,
                )

                stats = ppo_update(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    use_amp=use_amp,
                    region_obs=buf_region,
                    global_obs=buf_global,
                    action_mask=buf_mask,
                    actions=buf_actions,
                    old_log_probs=buf_log_probs,
                    old_values=buf_values,
                    returns=returns,
                    advantages=advantages,
                    is_learner=buf_is_learner,
                    update_epochs=args.update_epochs,
                    minibatch_size=args.minibatch_size,
                    clip_coef=args.clip_coef,
                    ent_coef=args.ent_coef,
                    vf_coef=args.vf_coef,
                    max_grad_norm=args.max_grad_norm,
                    rng=rng,
                    target_kl=args.target_kl,
                )

                if args.snapshot_interval > 0 and update % args.snapshot_interval == 0:
                    snapshot_pool.push(update, model)

                eval_wr_str = ""
                eval_inst_str = ""
                eval_heur_wr_str = ""
                eval_heur_inst_str = ""
                eval_macro_wr_str = ""
                eval_macro_inst_str = ""
                eval_console = ""
                if args.eval_interval > 0 and update % args.eval_interval == 0:
                    eval_res = evaluate_model_vs_random(
                        model=model,
                        env_or_kwargs=env,
                        num_games=args.eval_games,
                        device=device,
                        deterministic=args.eval_deterministic,
                        seed=args.seed + update * 31,
                    )
                    eval_wr = eval_res["win_rate"]
                    eval_inst = eval_res["instant_win_rate"]
                    eval_wr_str = f"{eval_wr:.4f}"
                    eval_inst_str = f"{eval_inst:.4f}"
                    eval_console = (
                        f" | rand_wr={eval_wr * 100.0:.1f}% "
                        f"(inst={eval_inst * 100.0:.1f}%)"
                    )

                    heur_wr: Optional[float] = None
                    macro_wr: Optional[float] = None

                    if args.eval_heuristic:
                        heur_res = evaluate_matchup(
                            env=env,
                            contender=(model, args.eval_deterministic),
                            opponent="heuristic",
                            num_games=args.eval_games,
                            device=device,
                            seed=args.seed + update * 53,
                        )
                        heur_wr = heur_res["win_rate"]
                        heur_inst = heur_res["instant_win_rate"]
                        eval_heur_wr_str = f"{heur_wr:.4f}"
                        eval_heur_inst_str = f"{heur_inst:.4f}"
                        eval_console += (
                            f" | heur_wr={heur_wr * 100.0:.1f}% "
                            f"(inst={heur_inst * 100.0:.1f}%, rnd={heur_res['avg_rounds']:.1f})"
                        )

                    if args.eval_macro:
                        macro_res = evaluate_matchup(
                            env=env,
                            contender=(model, args.eval_deterministic),
                            opponent="macro_defense",
                            num_games=args.eval_games,
                            device=device,
                            seed=args.seed + update * 71,
                        )
                        macro_wr = macro_res["win_rate"]
                        macro_inst = macro_res["instant_win_rate"]
                        eval_macro_wr_str = f"{macro_wr:.4f}"
                        eval_macro_inst_str = f"{macro_inst:.4f}"
                        eval_console += (
                            f" | macro_wr={macro_wr * 100.0:.1f}% "
                            f"(inst={macro_inst * 100.0:.1f}%, rnd={macro_res['avg_rounds']:.1f})"
                        )

                    if heur_wr is not None and macro_wr is not None:
                        cand_score = 0.5 * (heur_wr + macro_wr)
                        best_tag = " [NEW BEST vs HEUR+MACRO]"
                    elif heur_wr is not None:
                        cand_score = heur_wr
                        best_tag = " [NEW BEST vs HEUR]"
                    elif macro_wr is not None:
                        cand_score = macro_wr
                        best_tag = " [NEW BEST vs MACRO]"
                    else:
                        cand_score = eval_wr
                        best_tag = " [NEW BEST]"

                    if cand_score > best_eval_wr:
                        best_eval_wr = cand_score
                        save_checkpoint(
                            save_dir / "best.pt",
                            model,
                            optimizer,
                            scaler,
                            model_config,
                            global_step,
                            update,
                            best_eval_wr,
                        )
                        eval_console += best_tag

                    # Re-reset vectorized envs after reusing env for evaluation
                    batch = env.reset()
                    ep_len_tracker.fill(0)

                if args.save_interval > 0 and (update % args.save_interval == 0 or update == total_updates):
                    save_checkpoint(
                        save_dir / "latest.pt",
                        model,
                        optimizer,
                        scaler,
                        model_config,
                        global_step,
                        update,
                        best_eval_wr,
                    )
                    save_checkpoint(
                        save_dir / f"update_{update}.pt",
                        model,
                        optimizer,
                        scaler,
                        model_config,
                        global_step,
                        update,
                        best_eval_wr,
                    )

                elapsed = time.perf_counter() - t_update_start
                fps = steps_per_update / max(elapsed, 1e-6)
                ep_len_mean = float(np.mean(completed_ep_lens)) if completed_ep_lens else 0.0

                csv_writer.writerow(
                    [
                        update,
                        global_step,
                        f"{fps:.1f}",
                        total_games_completed,
                        f"{ep_len_mean:.1f}",
                        f"{stats['policy_loss']:.6f}",
                        f"{stats['value_loss']:.6f}",
                        f"{stats['entropy']:.6f}",
                        f"{stats['approx_kl']:.6f}",
                        f"{stats['clipfrac']:.4f}",
                        f"{stats['grad_norm']:.4f}",
                        f"{stats['explained_variance']:.4f}",
                        f"{current_lr:.6e}",
                        f"{current_shaping_coef:.6f}",
                        eval_wr_str,
                        eval_inst_str,
                        eval_heur_wr_str,
                        eval_heur_inst_str,
                        eval_macro_wr_str,
                        eval_macro_inst_str,
                    ]
                )
                csv_file.flush()

                print(
                    f"[Upd {update:4d}/{total_updates}] steps={global_step:,} | fps={fps:,.0f} | "
                    f"games={total_games_completed} | pg={stats['policy_loss']:.4f} | "
                    f"vf={stats['value_loss']:.4f} | ent={stats['entropy']:.3f} | "
                    f"kl={stats['approx_kl']:.4f} | lr={current_lr:.2e} | "
                    f"shp={current_shaping_coef:.4f}{eval_console}",
                    flush=True,
                )

                if global_step >= args.total_steps:
                    break
        except KeyboardInterrupt:
            print("\n[AGoT PPO] Interrupted by user; saving latest.pt before exit...")
            save_checkpoint(
                save_dir / "latest.pt",
                model,
                optimizer,
                scaler,
                model_config,
                global_step,
                current_update,
                best_eval_wr,
            )
        finally:
            csv_file.close()


if __name__ == "__main__":
    main()
