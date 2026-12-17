from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import AgotVecEnv
from eval_bot import build_model_from_checkpoint, load_checkpoint, resolve_device
from eval_tournament import evaluate_matchup
from mcts_runner import (
    DEFAULT_MCTS_SEARCH_PHASES,
    BatchedGpuEvaluator,
    MctsSearchConfig,
    generate_alphazero_selfplay_episodes,
    resolve_input_path,
    resolve_output_dir,
)
from model import AgotGraphPolicyValueNet, hl_gauss_targets
from ppo_train import (
    _amp_autocast,
    _make_grad_scaler,
    compute_scheduled_lr,
)


def _save_az_checkpoint(
    path: Path,
    model: AgotGraphPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    config: dict[str, Any],
    total_steps: int,
    gen: int,
    total_games: int,
    best_eval_wr: float,
    best_macro_wr: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config,
        "total_steps": int(total_steps),
        "generation": int(gen),
        "gen": int(gen),
        "update": int(gen),
        "total_games": int(total_games),
        "best_eval_wr": float(best_eval_wr),
        "best_macro_wr": float(best_macro_wr),
    }
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(path))


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    shutil.copy2(str(src), str(tmp))
    os.replace(str(tmp), str(dst))


def _clone_frozen_model(model: AgotGraphPolicyValueNet, device: torch.device) -> AgotGraphPolicyValueNet:
    clone = copy.deepcopy(model).to(device)
    clone.eval()
    for p in clone.parameters():
        p.requires_grad_(False)
    return clone


_CSV_FIELDS = [
    "generation",
    "total_steps",
    "total_games",
    "lr",
    "selfplay_sec",
    "train_sec",
    "eval_sec",
    "ep_avg_rounds",
    "ep_avg_steps",
    "searches",
    "avg_search_depth",
    "searches_per_sec",
    "buffer_samples",
    "policy_loss",
    "value_loss",
    "kl_anchor",
    "aux_reg_ce",
    "aux_econ_mse",
    "intent_order_ce",
    "policy_top1_acc",
    "aux_region_acc",
    "intent_order_acc",
    "value_mse",
    "grad_norm",
    "gate_wr",
    "promoted",
    "raw_vs_base_wr",
    "raw_vs_base_7c",
    "raw_vs_macro_wr",
    "raw_vs_macro_7c",
    "raw_vs_heur_wr",
    "raw_vs_heur_7c",
    "is_best",
]


class RollingAlphaZeroBuffer:
    """Rolling generation-windowed replay buffer for AlphaZero Expert Iteration."""

    def __init__(self, max_gens: int = 3) -> None:
        self.max_gens = max(1, int(max_gens))
        self.generations: deque[dict[str, np.ndarray]] = deque(maxlen=self.max_gens)

    def __len__(self) -> int:
        return sum(int(g["region_obs"].shape[0]) for g in self.generations)

    def add_episodes(
        self,
        episodes: list[dict[str, Any]],
        value_blend: float,
    ) -> dict[str, Any]:
        if not episodes:
            raise ValueError("Cannot add empty episode list to RollingAlphaZeroBuffer")

        blend = float(min(1.0, max(0.0, value_blend)))
        reg_list: list[np.ndarray] = []
        glob_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        has_pi_list: list[np.ndarray] = []
        pi_list: list[np.ndarray] = []
        v_target_list: list[np.ndarray] = []
        fut_ctrl_list: list[np.ndarray] = []
        fut_econ_list: list[np.ndarray] = []
        opp_ord_list: list[np.ndarray] = []

        for ep in episodes:
            l_steps = int(ep["region_obs"].shape[0])
            num_regions = int(ep["region_obs"].shape[1])
            z = np.asarray(ep["terminal_rewards"], dtype=np.float32)[None, :]  # (1, P)
            z_bcast = np.broadcast_to(z, (l_steps, z.shape[1])).copy()
            has_pi = np.asarray(ep["has_policy_target"], dtype=bool)
            root_q = np.asarray(ep["root_q"], dtype=np.float32)

            v_target = z_bcast
            if blend > 0.0 and has_pi.any():
                v_target[has_pi] = (1.0 - blend) * z_bcast[has_pi] + blend * root_q[has_pi]

            reg_list.append(np.asarray(ep["region_obs"], dtype=np.float32))
            glob_list.append(np.asarray(ep["global_obs"], dtype=np.float32))
            mask_list.append(np.asarray(ep["action_mask"], dtype=np.uint8))
            has_pi_list.append(has_pi)
            pi_list.append(np.asarray(ep["pi_target"], dtype=np.float32))
            v_target_list.append(v_target.astype(np.float32, copy=False))
            fut_ctrl_list.append(np.asarray(ep["future_region_ctrl"], dtype=np.int64))
            fut_econ_list.append(np.asarray(ep["future_house_econ"], dtype=np.float32))
            if "opp_order_target" in ep:
                opp_ord_list.append(np.asarray(ep["opp_order_target"], dtype=np.int64))
            else:
                opp_ord_list.append(np.full((l_steps, num_regions), -100, dtype=np.int64))

        gen_block = {
            "region_obs": np.concatenate(reg_list, axis=0),
            "global_obs": np.concatenate(glob_list, axis=0),
            "action_mask": np.concatenate(mask_list, axis=0),
            "has_policy_target": np.concatenate(has_pi_list, axis=0),
            "pi_target": np.concatenate(pi_list, axis=0),
            "v_target": np.concatenate(v_target_list, axis=0),
            "future_region_ctrl": np.concatenate(fut_ctrl_list, axis=0),
            "future_house_econ": np.concatenate(fut_econ_list, axis=0),
            "opp_order_target": np.concatenate(opp_ord_list, axis=0),
        }
        self.generations.append(gen_block)

        n_samples = int(gen_block["region_obs"].shape[0])
        n_pi = int(gen_block["has_policy_target"].sum())
        return {
            "new_samples": n_samples,
            "new_pi_samples": n_pi,
            "buffer_samples": len(self),
        }

    def materialize(self) -> dict[str, np.ndarray]:
        if not self.generations:
            raise RuntimeError("Replay buffer is empty")
        if len(self.generations) == 1:
            return self.generations[0]
        keys = self.generations[0].keys()
        return {k: np.concatenate([g[k] for g in self.generations], axis=0) for k in keys}


def train_generation_epochs(
    model: AgotGraphPolicyValueNet,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    dataset: dict[str, np.ndarray],
    device: torch.device,
    use_amp: bool,
    epochs: int,
    batch_size: int,
    aux_coef: float,
    max_grad_norm: float,
    rng: np.random.Generator,
    anchor_model: Optional[AgotGraphPolicyValueNet] = None,
    kl_anchor_coef: float = 0.0,
    intent_coef: float = 0.0,
    value_loss_coef: float = 0.5,
    hl_gauss_sigma_ratio: float = 0.75,
) -> dict[str, float]:
    """Train policy (masked CE vs piKL + KL anchor), value (MSE), world-model & opponent-intent aux heads."""
    total_samples = int(dataset["region_obs"].shape[0])
    if total_samples == 0:
        raise RuntimeError("Cannot train on 0 samples")
    eff_batch = max(1, min(int(batch_size), total_samples))
    num_classes_ctrl = model.player_count + 1
    use_kl_anchor = anchor_model is not None and float(kl_anchor_coef) > 0.0
    if anchor_model is not None:
        anchor_model.eval()

    model.train()
    policy_losses: list[float] = []
    value_losses: list[float] = []
    kl_anchor_losses: list[float] = []
    aux_reg_ces: list[float] = []
    aux_econ_mses: list[float] = []
    intent_order_ces: list[float] = []
    grad_norms: list[float] = []
    value_mses: list[float] = []

    top1_correct = 0
    top1_total = 0
    aux_reg_correct = 0
    aux_reg_total = 0
    intent_ord_correct = 0
    intent_ord_total = 0

    reg_all = dataset["region_obs"]
    glob_all = dataset["global_obs"]
    mask_all = dataset["action_mask"]
    has_pi_all = dataset["has_policy_target"]
    pi_all = dataset["pi_target"]
    vt_all = dataset["v_target"]
    fc_all = dataset["future_region_ctrl"]
    fe_all = dataset["future_house_econ"]
    oo_all = dataset["opp_order_target"]

    for _epoch in range(max(1, int(epochs))):
        perm = rng.permutation(total_samples)
        for start in range(0, total_samples, eff_batch):
            idx = perm[start : start + eff_batch]
            b_reg = torch.from_numpy(np.ascontiguousarray(reg_all[idx])).to(device)
            b_glob = torch.from_numpy(np.ascontiguousarray(glob_all[idx])).to(device)
            b_mask = torch.from_numpy(np.ascontiguousarray(mask_all[idx])).to(device)
            b_has_pi = torch.from_numpy(np.ascontiguousarray(has_pi_all[idx])).to(device)
            b_pi = torch.from_numpy(np.ascontiguousarray(pi_all[idx])).to(device)
            b_vt = torch.from_numpy(np.ascontiguousarray(vt_all[idx])).to(device)
            b_fc = torch.from_numpy(np.ascontiguousarray(fc_all[idx])).to(device)
            b_fe = torch.from_numpy(np.ascontiguousarray(fe_all[idx])).to(device)
            b_oo = torch.from_numpy(np.ascontiguousarray(oo_all[idx])).to(device)

            optimizer.zero_grad(set_to_none=True)

            with _amp_autocast(device, use_amp):
                (
                    logits,
                    values,
                    value_logits,
                    aux_reg_logits,
                    aux_econ,
                    aux_opp_ord_logits,
                ) = model.forward_all_aux_with_vdist(b_reg, b_glob, b_mask)

            # Policy, Value, and Aux losses in float32 for numerical stability
            logits_f = logits.float()
            values_f = values.float()
            legal = b_mask > 0
            legal_logits = logits_f.masked_fill(~legal, -1e9)
            log_probs = F.log_softmax(legal_logits, dim=-1)
            safe_log_probs = torch.where(legal, log_probs, torch.zeros_like(log_probs))

            pi_count = int(b_has_pi.sum().item())
            if pi_count > 0:
                ce_vec = -(b_pi[b_has_pi] * safe_log_probs[b_has_pi]).sum(dim=-1)
                policy_loss = ce_vec.mean()
                with torch.no_grad():
                    pred_top1 = legal_logits[b_has_pi].argmax(dim=-1)
                    targ_top1 = b_pi[b_has_pi].argmax(dim=-1)
                    top1_correct += int((pred_top1 == targ_top1).sum().item())
                    top1_total += pi_count
            else:
                policy_loss = torch.zeros((), device=device, dtype=torch.float32)

            raw_val_mse = F.mse_loss(values_f, b_vt)
            if model.value_num_bins > 1 and value_logits is not None:
                bin_width = 2.0 / float(model.value_num_bins - 1)
                sigma = float(hl_gauss_sigma_ratio) * bin_width
                target_probs = hl_gauss_targets(b_vt, model.value_bin_edges, sigma=sigma)
                log_q = F.log_softmax(value_logits.float(), dim=-1)
                log_p = torch.log(target_probs.clamp(min=1e-8))
                val_kl = (target_probs * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).mean()
                value_loss = float(value_loss_coef) * val_kl
            else:
                value_loss = float(value_loss_coef) * raw_val_mse

            if use_kl_anchor:
                assert anchor_model is not None
                with torch.no_grad(), _amp_autocast(device, use_amp):
                    anc_logits, _ = anchor_model(b_reg, b_glob, b_mask)
                anc_legal_logits = anc_logits.float().masked_fill(~legal, -1e9)
                log_p_anc = F.log_softmax(anc_legal_logits, dim=-1)
                safe_log_p_anc = torch.where(legal, log_p_anc, torch.zeros_like(log_p_anc))
                p_anc = torch.softmax(anc_legal_logits, dim=-1) * legal.to(torch.float32)
                p_anc = p_anc / p_anc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                kl_vec = (p_anc * (safe_log_p_anc - safe_log_probs)).sum(dim=-1).clamp(min=0.0)
                kl_anchor = kl_vec.mean()
            else:
                kl_anchor = torch.zeros((), device=device, dtype=torch.float32)

            if aux_reg_logits is not None and aux_econ is not None and aux_coef > 0.0:
                aux_reg_ce = F.cross_entropy(
                    aux_reg_logits.float().reshape(-1, num_classes_ctrl),
                    b_fc.reshape(-1),
                )
                aux_econ_mse = F.mse_loss(aux_econ.float(), b_fe)
                aux_loss = aux_reg_ce + aux_econ_mse
                with torch.no_grad():
                    pred_ctrl = aux_reg_logits.argmax(dim=-1)
                    aux_reg_correct += int((pred_ctrl == b_fc).sum().item())
                    aux_reg_total += int(b_fc.numel())
            else:
                aux_reg_ce = torch.zeros((), device=device, dtype=torch.float32)
                aux_econ_mse = torch.zeros((), device=device, dtype=torch.float32)
                aux_loss = torch.zeros((), device=device, dtype=torch.float32)

            intent_valid_count = int((b_oo >= 0).sum().item())
            if aux_opp_ord_logits is not None and float(intent_coef) > 0.0 and intent_valid_count > 0:
                intent_order_ce = F.cross_entropy(
                    aux_opp_ord_logits.float().reshape(-1, 5),
                    b_oo.reshape(-1),
                    ignore_index=-100,
                )
                with torch.no_grad():
                    valid_oo = b_oo >= 0
                    pred_oo = aux_opp_ord_logits.argmax(dim=-1)
                    intent_ord_correct += int((pred_oo[valid_oo] == b_oo[valid_oo]).sum().item())
                    intent_ord_total += intent_valid_count
            else:
                intent_order_ce = torch.zeros((), device=device, dtype=torch.float32)

            total_loss = (
                policy_loss
                + value_loss
                + float(aux_coef) * aux_loss
                + float(intent_coef) * intent_order_ce
                + float(kl_anchor_coef) * kl_anchor
            )
            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f"Non-finite training loss encountered: policy={policy_loss.item()}, "
                    f"value={value_loss.item()}, kl={kl_anchor.item()}, "
                    f"aux={aux_loss.item()}, intent={intent_order_ce.item()}"
                )

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            if pi_count > 0:
                policy_losses.append(float(policy_loss.detach().item()))
            value_losses.append(float(value_loss.detach().item()))
            value_mses.append(float(raw_val_mse.detach().item()))
            kl_anchor_losses.append(float(kl_anchor.detach().item()))
            aux_reg_ces.append(float(aux_reg_ce.detach().item()))
            aux_econ_mses.append(float(aux_econ_mse.detach().item()))
            if aux_opp_ord_logits is not None and float(intent_coef) > 0.0 and intent_valid_count > 0:
                intent_order_ces.append(float(intent_order_ce.detach().item()))
            grad_norms.append(
                float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)
            )

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "value_mse": float(np.mean(value_mses)) if value_mses else 0.0,
        "kl_anchor": float(np.mean(kl_anchor_losses)) if kl_anchor_losses else 0.0,
        "aux_reg_ce": float(np.mean(aux_reg_ces)) if aux_reg_ces else 0.0,
        "aux_econ_mse": float(np.mean(aux_econ_mses)) if aux_econ_mses else 0.0,
        "intent_order_ce": float(np.mean(intent_order_ces)) if intent_order_ces else 0.0,
        "policy_top1_acc": (top1_correct / top1_total) if top1_total > 0 else 0.0,
        "aux_region_acc": (aux_reg_correct / aux_reg_total) if aux_reg_total > 0 else 0.0,
        "intent_order_acc": (intent_ord_correct / intent_ord_total) if intent_ord_total > 0 else 0.0,
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
    }


def _append_metrics_csv(csv_path: Path, row: dict[str, Any]) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in _CSV_FIELDS})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AlphaZero Expert Iteration (Lookahead+piKL self-play + World-Model Aux Heads) trainer."
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default="ai-training/checkpoints/3p_4070ti_v3/latest.pt",
        help="Warm-start checkpoint path (backbone/policy/value loaded with strict=False).",
    )
    parser.add_argument(
        "--baseline-ckpt",
        type=str,
        default="ai-training/checkpoints/3p_4070ti_v3/latest.pt",
        help="Baseline checkpoint evaluated against RAW (0-search) trained model each generation.",
    )
    parser.add_argument("--players", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--games-per-gen", type=int, default=180)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--full-search-prob", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=18)
    parser.add_argument("--rollouts-per-action", type=int, default=1)
    parser.add_argument("--sim-rollouts-on-hidden", type=int, default=1)
    parser.add_argument("--pikl-temp", type=float, default=0.08)
    parser.add_argument("--rollout-sample-temp", type=float, default=0.5)
    parser.add_argument("--early-temp", type=float, default=0.45)
    parser.add_argument("--late-temp", type=float, default=0.15)
    parser.add_argument("--all-phases", action="store_true")
    parser.add_argument("--buffer-gens", type=int, default=3)
    parser.add_argument("--train-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "constant"])
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--value-blend", type=float, default=0.4)
    parser.add_argument(
        "--value-num-bins",
        type=int,
        default=1,
        help="Value head bins: 1 for scalar Tanh MSE, >=3 (e.g. 21) for HL-Gauss distributional Critic.",
    )
    parser.add_argument(
        "--hl-gauss-sigma-ratio",
        type=float,
        default=0.75,
        help="HL-Gauss smoothing sigma / bin_width ratio (ICML 2024 default: 0.75).",
    )
    parser.add_argument(
        "--value-loss-coef",
        type=float,
        default=None,
        help="Value loss coefficient (defaults to 0.5 for scalar MSE, 0.35 for HL-Gauss KL).",
    )
    parser.add_argument("--aux-coef", type=float, default=0.25)
    parser.add_argument(
        "--intent-coef",
        type=float,
        default=0.0,
        help="Weight for self-supervised Opponent Order Intent head (0 disables intent head).",
    )
    parser.add_argument("--kl-anchor-coef", type=float, default=0.05)
    parser.add_argument("--future-offset", type=int, default=35)
    parser.add_argument("--macro-game-frac", type=float, default=0.15)
    parser.add_argument("--pfsp-game-frac", type=float, default=0.10)
    parser.add_argument(
        "--gatekeep",
        action="store_true",
        help="Enable AlphaGo Zero champion gatekeeping + automatic rollback on rejection.",
    )
    parser.add_argument(
        "--gate-threshold",
        type=float,
        default=0.355,
        help="Minimum RAW win rate vs 2x current champion required for promotion.",
    )
    parser.add_argument(
        "--gate-games",
        type=int,
        default=45,
        help="Balanced games played per generation for champion gatekeeping.",
    )
    parser.add_argument(
        "--min-macro-wr",
        type=float,
        default=0.65,
        help="Anti-forgetting guardrail: minimum RAW win rate vs 2x MacroDefenseBot for promotion.",
    )
    parser.add_argument("--eval-games", type=int, default=30)
    parser.add_argument("--eval-workers", type=int, default=10)
    parser.add_argument("--eval-envs-per-worker", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-dir", type=str, default="ai-training/checkpoints/3p_4070ti_v4")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Resume training from <save-dir>/latest.pt (or an explicit checkpoint path).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.generations < 1:
        raise ValueError(f"--generations must be >= 1, got {args.generations}")
    if args.games_per_gen < 1:
        raise ValueError(f"--games-per-gen must be >= 1, got {args.games_per_gen}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    save_dir = resolve_output_dir(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = save_dir / "metrics.csv"

    resume_path: Optional[Path] = None
    if args.resume is not None:
        resume_path = (
            (save_dir / "latest.pt")
            if args.resume == "__AUTO__"
            else resolve_input_path(args.resume)
        )
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    init_path = resolve_input_path(args.init_weights)
    if resume_path is None and not init_path.is_file():
        raise FileNotFoundError(f"Init weights checkpoint not found: {init_path}")

    baseline_path = resolve_input_path(args.baseline_ckpt)
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_path}")

    # Load model architecture config from resume or init_weights
    source_ckpt = load_checkpoint(resume_path if resume_path is not None else init_path, map_location=device)
    src_cfg = source_ckpt["config"]
    ckpt_players = int(src_cfg["player_count"])
    if ckpt_players != args.players:
        raise ValueError(
            f"Source checkpoint was built for {ckpt_players}P, expected --players {args.players}."
        )

    encoder_version = int(src_cfg.get("encoder_version", 2))
    enable_intent_head = bool(args.intent_coef > 0.0 or src_cfg.get("enable_intent_head", False))
    src_value_bins = int(src_cfg.get("value_num_bins", 1))
    value_num_bins = int(args.value_num_bins) if int(args.value_num_bins) > 1 else src_value_bins
    value_loss_coef = (
        float(args.value_loss_coef)
        if args.value_loss_coef is not None
        else (0.35 if value_num_bins > 1 else 0.5)
    )
    model_config: dict[str, Any] = dict(src_cfg)
    model_config["enable_aux_heads"] = True
    model_config["enable_intent_head"] = enable_intent_head
    model_config["value_num_bins"] = value_num_bins

    model = AgotGraphPolicyValueNet(
        num_regions=int(model_config["num_regions"]),
        region_feat_dim=int(model_config["region_feat_dim"]),
        global_feat_dim=int(model_config["global_feat_dim"]),
        action_dim=int(model_config["action_dim"]),
        player_count=args.players,
        d_model=int(model_config.get("d_model", 192)),
        n_heads=int(model_config.get("n_heads", 6)),
        n_layers=int(model_config.get("n_layers", 4)),
        adjacency=model_config.get("adjacency"),
        enable_aux_heads=True,
        enable_intent_head=enable_intent_head,
        value_num_bins=value_num_bins,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = _make_grad_scaler(device, args.amp)

    start_gen = 0
    total_steps = 0
    total_games = 0
    best_score: tuple[float, float] = (-1.0, -1.0)

    if resume_path is not None:
        incompat = model.load_state_dict(source_ckpt["model_state_dict"], strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in resume checkpoint: {incompat.unexpected_keys}")
        if "optimizer_state_dict" in source_ckpt:
            optimizer.load_state_dict(source_ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in source_ckpt and source_ckpt["scaler_state_dict"]:
            try:
                scaler.load_state_dict(source_ckpt["scaler_state_dict"])
            except Exception:
                pass
        start_gen = int(source_ckpt.get("generation", source_ckpt.get("update", 0)))
        total_steps = int(source_ckpt.get("total_steps", 0))
        total_games = int(source_ckpt.get("total_games", start_gen * args.games_per_gen))
        best_base = float(source_ckpt.get("best_eval_wr", -1.0))
        best_macro = float(source_ckpt.get("best_macro_wr", -1.0))
        best_score = (best_base, best_macro)
        print(
            f"[Resume] Loaded {resume_path} (gen={start_gen}, steps={total_steps:,}, "
            f"best_vs_base={best_base * 100.0:.1f}%, best_vs_macro={best_macro * 100.0:.1f}%)",
            flush=True,
        )
    else:
        src_sd = dict(source_ckpt["model_state_dict"])
        projected_dist_value = False
        old_val_w = src_sd.get("value_head.2.weight")
        old_val_b = src_sd.get("value_head.2.bias")
        if (
            value_num_bins > 1
            and old_val_w is not None
            and old_val_b is not None
            and int(old_val_w.shape[0]) == args.players
        ):
            src_sd.pop("value_head.2.weight", None)
            src_sd.pop("value_head.2.bias", None)
            src_sd.pop("value_bin_centers", None)
            src_sd.pop("value_bin_edges", None)
            projected_dist_value = True

        incompat = model.load_state_dict(src_sd, strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in init checkpoint: {incompat.unexpected_keys}")
        bad_missing = [
            k
            for k in incompat.missing_keys
            if not (
                k.startswith("aux_region_ctrl_head.")
                or k.startswith("aux_house_econ_head.")
                or k.startswith("aux_opp_order_head.")
                or k in ("value_bin_centers", "value_bin_edges")
                or (projected_dist_value and k in ("value_head.2.weight", "value_head.2.bias"))
            )
        ]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing backbone/head keys during warm-start: {bad_missing}")
        if projected_dist_value:
            assert old_val_w is not None and old_val_b is not None
            model.init_dist_value_head_from_scalar(old_val_w, old_val_b, alpha=3.2)
        dist_msg = (
            f" + Langevin-projected scalar value head -> {value_num_bins}-bin HL-Gauss"
            if projected_dist_value
            else ""
        )
        print(
            f"[Warm-Start] Loaded backbone+policy+value from {init_path} "
            f"(initialized {len(incompat.missing_keys)} new tensors{dist_msg})",
            flush=True,
        )

    champion_model = _clone_frozen_model(model, device)
    champion_path = save_dir / "champion.pt"
    if resume_path is not None and champion_path.is_file():
        champ_ckpt = load_checkpoint(champion_path, map_location=device)
        champion_model.load_state_dict(champ_ckpt["model_state_dict"], strict=False)
        champion_model.eval()
        # Ensure candidate starts cleanly from current champion weights on resume
        model.load_state_dict(champion_model.state_dict())
        print(
            f"[Gatekeep] Loaded frozen champion from {champion_path} "
            f"(gen={champ_ckpt.get('generation', champ_ckpt.get('update', '?'))})",
            flush=True,
        )
    elif args.gatekeep and not champion_path.is_file():
        _save_az_checkpoint(
            champion_path,
            model=champion_model,
            optimizer=optimizer,
            scaler=scaler,
            config=model_config,
            total_steps=total_steps,
            gen=start_gen,
            total_games=total_games,
            best_eval_wr=best_score[0],
            best_macro_wr=best_score[1],
        )

    past_champions: deque[dict[str, torch.Tensor]] = deque(maxlen=6)
    if args.gatekeep:
        past_champions.append({k: v.detach().cpu().clone() for k, v in champion_model.state_dict().items()})

    baseline_model, baseline_ckpt = build_model_from_checkpoint(baseline_path, device)
    base_players = int(baseline_ckpt["config"]["player_count"])
    if base_players != args.players:
        raise ValueError(
            f"Baseline checkpoint {baseline_path} is {base_players}P, expected {args.players}P."
        )
    eval_encoder_version = max(
        encoder_version, int(baseline_ckpt["config"].get("encoder_version", 1))
    )

    search_cfg = MctsSearchConfig(
        search_mode="lookahead",
        top_k=args.top_k,
        horizon=args.horizon,
        rollouts_per_action=args.rollouts_per_action,
        sim_rollouts_on_hidden=args.sim_rollouts_on_hidden,
        pikl_temp=args.pikl_temp,
        rollout_sample_temp=args.rollout_sample_temp,
        temperature=args.early_temp,
    )
    search_phases = None if args.all_phases else DEFAULT_MCTS_SEARCH_PHASES
    replay_buffer = RollingAlphaZeroBuffer(max_gens=args.buffer_gens)

    gate_str = (
        f"gatekeep=ON (thr={args.gate_threshold * 100.0:.1f}%, games={args.gate_games}, "
        f"min_macro={args.min_macro_wr * 100.0:.1f}%)"
        if args.gatekeep
        else "gatekeep=OFF"
    )
    print(
        f"[AGoT AlphaZero v5] players={args.players}P | encoder=v{encoder_version} | "
        f"gens={start_gen + 1}..{start_gen + args.generations} | games/gen={args.games_per_gen} | "
        f"workers={args.workers} | full_search_prob={args.full_search_prob} | "
        f"mix=(macro={args.macro_game_frac:.2f}, pfsp={args.pfsp_game_frac:.2f}) | "
        f"{search_cfg.describe()} | temp=({args.early_temp}/{args.late_temp}) | "
        f"buffer_gens={args.buffer_gens} | epochs={args.train_epochs} | bs={args.batch_size} | "
        f"lr={args.lr} ({args.lr_schedule}) | value_blend={args.value_blend} | "
        f"val_head={'HL-Gauss-' + str(value_num_bins) + 'b' if value_num_bins > 1 else 'scalar-MSE'} "
        f"(coef={value_loss_coef:.2f}) | "
        f"aux_coef={args.aux_coef} (offset=+{args.future_offset}) | "
        f"intent_coef={args.intent_coef} | kl_anchor={args.kl_anchor_coef} | {gate_str} | "
        f"device={device} | amp={args.amp} | save_dir={save_dir}",
        flush=True,
    )

    last_completed_gen = start_gen
    try:
        for gen_offset in range(1, args.generations + 1):
            gen = start_gen + gen_offset
            progress = (gen_offset - 1) / max(1, args.generations - 1)
            cur_lr = compute_scheduled_lr(args.lr, progress=progress, schedule=args.lr_schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            print(
                f"\n==================== GENERATION {gen} (lr={cur_lr:.2e}) ====================",
                flush=True,
            )

            # 1. Self-play Expert Iteration ALWAYS generated by frozen champion_model
            champion_model.eval()
            champ_evaluator = BatchedGpuEvaluator(
                champion_model,
                device=device,
                use_bf16=bool(args.amp),
                warmup=True,
            )
            pfsp_temp_model: Optional[AgotGraphPolicyValueNet] = None
            pfsp_evaluator: Optional[BatchedGpuEvaluator] = None
            if args.pfsp_game_frac > 0.0:
                if len(past_champions) == 0 or rng.random() < 0.5:
                    pfsp_evaluator = BatchedGpuEvaluator(
                        baseline_model,
                        device=device,
                        use_bf16=bool(args.amp),
                        warmup=True,
                    )
                else:
                    chosen_sd = past_champions[int(rng.integers(len(past_champions)))]
                    pfsp_temp_model = _clone_frozen_model(champion_model, device)
                    pfsp_temp_model.load_state_dict(chosen_sd)
                    pfsp_evaluator = BatchedGpuEvaluator(
                        pfsp_temp_model,
                        device=device,
                        use_bf16=bool(args.amp),
                        warmup=True,
                    )

            sp_seed = int(args.seed) + gen * 100003
            sp_res = generate_alphazero_selfplay_episodes(
                primary_evaluator=champ_evaluator,
                search_cfg=search_cfg,
                num_games=args.games_per_gen,
                num_workers=args.workers,
                encoder_version=encoder_version,
                full_search_prob=args.full_search_prob,
                early_temp=args.early_temp,
                late_temp=args.late_temp,
                early_temp_rounds=3,
                future_offset=args.future_offset,
                search_phases=search_phases,
                base_seed=sp_seed,
                macro_game_frac=args.macro_game_frac,
                pfsp_game_frac=args.pfsp_game_frac,
                pfsp_evaluator=pfsp_evaluator,
            )
            episodes = sp_res["episodes"]
            sp_sec = float(sp_res["elapsed_sec"])
            g_counts = sp_res["game_counts"]
            ep_avg_rounds = float(np.mean([e["rounds"] for e in episodes])) if episodes else 0.0
            ep_avg_steps = float(np.mean([e["episode_steps"] for e in episodes])) if episodes else 0.0

            buf_stats = replay_buffer.add_episodes(episodes, value_blend=args.value_blend)
            total_steps += int(buf_stats["new_samples"])
            total_games += len(episodes)

            print(
                f"[Gen {gen} Self-Play] {len(episodes)} games "
                f"(self={g_counts['self_play']}, macro={g_counts['vs_macro']}, pfsp={g_counts['vs_pfsp']}) "
                f"in {sp_sec:.1f}s | steps=+{buf_stats['new_samples']:,} "
                f"(pi_targets={buf_stats['new_pi_samples']:,}, buffer={buf_stats['buffer_samples']:,}) | "
                f"avgR={ep_avg_rounds:.2f} | avgSteps={ep_avg_steps:.1f} | "
                f"searches={sp_res['total_searches']:,} "
                f"(depth={sp_res['avg_search_depth']:.2f}, {sp_res['searches_per_sec']:.2f}/s, "
                f"batch={sp_res['avg_eval_batch']:.2f})",
                flush=True,
            )

            del champ_evaluator, pfsp_evaluator, pfsp_temp_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # 2. Train candidate model on rolling replay buffer with KL anchor to champion_model
            t_train0 = time.perf_counter()
            dataset = replay_buffer.materialize()
            train_stats = train_generation_epochs(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                dataset=dataset,
                device=device,
                use_amp=bool(args.amp),
                epochs=args.train_epochs,
                batch_size=args.batch_size,
                aux_coef=args.aux_coef,
                max_grad_norm=args.max_grad_norm,
                rng=rng,
                anchor_model=champion_model,
                kl_anchor_coef=args.kl_anchor_coef,
                intent_coef=args.intent_coef,
                value_loss_coef=value_loss_coef,
                hl_gauss_sigma_ratio=args.hl_gauss_sigma_ratio,
            )
            train_sec = time.perf_counter() - t_train0
            intent_str = (
                f" | intent_ord_ce={train_stats['intent_order_ce']:.4f} "
                f"(acc={train_stats['intent_order_acc'] * 100.0:.1f}%)"
                if args.intent_coef > 0.0
                else ""
            )
            val_loss_str = (
                f"val_loss={train_stats['value_loss']:.4f}, " if value_num_bins > 1 else ""
            )
            print(
                f"[Gen {gen} Train] {train_sec:.1f}s | policy_ce={train_stats['policy_loss']:.4f} "
                f"(top1={train_stats['policy_top1_acc'] * 100.0:.1f}%) | "
                f"{val_loss_str}val_mse={train_stats['value_mse']:.4f} | "
                f"kl_anchor={train_stats['kl_anchor']:.5f} | "
                f"aux_reg_ce={train_stats['aux_reg_ce']:.4f} "
                f"(acc={train_stats['aux_region_acc'] * 100.0:.1f}%) | "
                f"aux_econ_mse={train_stats['aux_econ_mse']:.4f}{intent_str} | "
                f"gnorm={train_stats['grad_norm']:.3f}",
                flush=True,
            )

            # 3. Evaluate RAW (0-search, deterministic) candidate vs champion (if gated), baseline, Macro, Heuristic
            t_eval0 = time.perf_counter()
            model.eval()
            res_gate: Optional[dict[str, Any]] = None
            with AgotVecEnv(
                player_count=args.players,
                num_workers=args.eval_workers,
                envs_per_worker=args.eval_envs_per_worker,
                seed=int(args.seed) + gen * 10007,
                encoder_version=eval_encoder_version,
            ) as eval_env:
                if args.gatekeep:
                    res_gate = evaluate_matchup(
                        eval_env,
                        contender=(model, True),
                        opponent=(champion_model, True),
                        num_games=args.gate_games,
                        device=device,
                        seed=int(args.seed) + gen * 101 + 0,
                    )
                res_base = evaluate_matchup(
                    eval_env,
                    contender=(model, True),
                    opponent=(baseline_model, True),
                    num_games=args.eval_games,
                    device=device,
                    seed=int(args.seed) + gen * 101 + 1,
                )
                res_macro = evaluate_matchup(
                    eval_env,
                    contender=(model, True),
                    opponent="macro_defense",
                    num_games=args.eval_games,
                    device=device,
                    seed=int(args.seed) + gen * 101 + 2,
                )
                res_heur = evaluate_matchup(
                    eval_env,
                    contender=(model, True),
                    opponent="heuristic",
                    num_games=args.eval_games,
                    device=device,
                    seed=int(args.seed) + gen * 101 + 3,
                )
            eval_sec = time.perf_counter() - t_eval0

            base_wr = float(res_base["win_rate"])
            macro_wr = float(res_macro["win_rate"])
            heur_wr = float(res_heur["win_rate"])
            gate_wr = float(res_gate["win_rate"]) if res_gate is not None else base_wr

            if args.gatekeep:
                promoted = (gate_wr >= args.gate_threshold) and (macro_wr >= args.min_macro_wr)
                gate_tag = (
                    f"vs Champ: {gate_wr * 100.0:.1f}% ({res_gate['wins']}/{res_gate['games_played']}) | "
                )
            else:
                promoted = True
                gate_tag = ""

            cand_score = (base_wr, macro_wr)
            is_best = bool(promoted and (cand_score > best_score or args.gatekeep))
            if is_best:
                best_score = max(best_score, cand_score)

            status_tag = ""
            if args.gatekeep:
                status_tag = "  <-- PROMOTED CHAMPION!" if promoted else "  <-- REJECTED (ROLLBACK TO CHAMPION)"
            elif is_best:
                status_tag = "  <-- NEW BEST!"

            print(
                f"[Gen {gen} RAW Eval (0-search det)] {eval_sec:.1f}s | {gate_tag}"
                f"vs Base({baseline_path.parent.name}/{baseline_path.name}): "
                f"{base_wr * 100.0:.1f}% ({res_base['wins']}/{res_base['games_played']}, "
                f"7C={res_base['instant_win_rate'] * 100.0:.1f}%) | "
                f"vs Macro: {macro_wr * 100.0:.1f}% ({res_macro['wins']}/{res_macro['games_played']}) | "
                f"vs Heur: {heur_wr * 100.0:.1f}% ({res_heur['wins']}/{res_heur['games_played']})"
                f"{status_tag}",
                flush=True,
            )

            # 4. Gatekeeping promotion / rollback + Checkpoints + metrics.csv
            last_completed_gen = gen
            latest_path = save_dir / "latest.pt"

            if args.gatekeep and not promoted:
                # Save rejected candidate separately for inspection, then roll back model & optimizer
                rej_path = save_dir / f"gen_{gen}_rejected.pt"
                _save_az_checkpoint(
                    rej_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=model_config,
                    total_steps=total_steps,
                    gen=gen,
                    total_games=total_games,
                    best_eval_wr=best_score[0],
                    best_macro_wr=best_score[1],
                )
                model.load_state_dict(champion_model.state_dict())
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=cur_lr,
                    weight_decay=args.weight_decay,
                )
                scaler = _make_grad_scaler(device, args.amp)
                _save_az_checkpoint(
                    latest_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=model_config,
                    total_steps=total_steps,
                    gen=gen,
                    total_games=total_games,
                    best_eval_wr=best_score[0],
                    best_macro_wr=best_score[1],
                )
            else:
                if args.gatekeep and promoted:
                    champion_model.load_state_dict(model.state_dict())
                    champion_model.eval()
                    past_champions.append(
                        {k: v.detach().cpu().clone() for k, v in champion_model.state_dict().items()}
                    )

                _save_az_checkpoint(
                    latest_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=model_config,
                    total_steps=total_steps,
                    gen=gen,
                    total_games=total_games,
                    best_eval_wr=best_score[0],
                    best_macro_wr=best_score[1],
                )
                _copy_atomic(latest_path, save_dir / f"gen_{gen}.pt")
                if args.gatekeep and promoted:
                    _copy_atomic(latest_path, champion_path)
                if is_best:
                    _copy_atomic(latest_path, save_dir / "best.pt")

            _append_metrics_csv(
                metrics_csv,
                {
                    "generation": gen,
                    "total_steps": total_steps,
                    "total_games": total_games,
                    "lr": cur_lr,
                    "selfplay_sec": round(sp_sec, 3),
                    "train_sec": round(train_sec, 3),
                    "eval_sec": round(eval_sec, 3),
                    "ep_avg_rounds": round(ep_avg_rounds, 3),
                    "ep_avg_steps": round(ep_avg_steps, 3),
                    "searches": int(sp_res["total_searches"]),
                    "avg_search_depth": round(float(sp_res["avg_search_depth"]), 3),
                    "searches_per_sec": round(float(sp_res["searches_per_sec"]), 3),
                    "buffer_samples": int(buf_stats["buffer_samples"]),
                    "policy_loss": round(train_stats["policy_loss"], 6),
                    "value_loss": round(train_stats["value_loss"], 6),
                    "kl_anchor": round(train_stats["kl_anchor"], 6),
                    "aux_reg_ce": round(train_stats["aux_reg_ce"], 6),
                    "aux_econ_mse": round(train_stats["aux_econ_mse"], 6),
                    "intent_order_ce": round(train_stats["intent_order_ce"], 6),
                    "policy_top1_acc": round(train_stats["policy_top1_acc"], 6),
                    "aux_region_acc": round(train_stats["aux_region_acc"], 6),
                    "intent_order_acc": round(train_stats["intent_order_acc"], 6),
                    "value_mse": round(train_stats["value_mse"], 6),
                    "grad_norm": round(train_stats["grad_norm"], 6),
                    "gate_wr": round(gate_wr, 6),
                    "promoted": int(promoted),
                    "raw_vs_base_wr": round(base_wr, 6),
                    "raw_vs_base_7c": round(float(res_base["instant_win_rate"]), 6),
                    "raw_vs_macro_wr": round(macro_wr, 6),
                    "raw_vs_macro_7c": round(float(res_macro["instant_win_rate"]), 6),
                    "raw_vs_heur_wr": round(heur_wr, 6),
                    "raw_vs_heur_7c": round(float(res_heur["instant_win_rate"]), 6),
                    "is_best": int(is_best),
                },
            )
    except KeyboardInterrupt:
        print("\n[AGoT AlphaZero v4] Interrupted by user; saving latest.pt before exit...", flush=True)
        _save_az_checkpoint(
            save_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            config=model_config,
            total_steps=total_steps,
            gen=last_completed_gen,
            total_games=total_games,
            best_eval_wr=best_score[0],
            best_macro_wr=best_score[1],
        )


if __name__ == "__main__":
    main()
