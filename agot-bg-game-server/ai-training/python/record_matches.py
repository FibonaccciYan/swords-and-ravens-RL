from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO, Optional

import numpy as np
import torch
from torch.distributions import Categorical

_THIS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import read_exact
from eval_bot import build_model_from_checkpoint, resolve_device, sample_uniform_legal_actions
from heuristic_bot import select_heuristic_actions
from macro_defense_bot import select_macro_defense_actions
from model import AgotGraphPolicyValueNet

_UINT32_LE = struct.Struct("<I")
_FLOAT32_LE = np.dtype("<f4")
_MAX_JSON_FRAME_BYTES = 64 * 1024 * 1024
_MASK_LOGIT_FILL = -1e9
_CMD_INFO = b'{"cmd":"info"}\n'
_CMD_EXPORT = b'{"cmd":"export"}\n'
_CMD_CLOSE = b'{"cmd":"close"}\n'

_MODE_TO_CATEGORY = {
    "vs_heuristic": "rl_vs_heuristic",
    "vs_macro": "rl_vs_macro",
    "mirror": "rl_mirror",
    "vs_random": "rl_vs_random",
    "vs_checkpoint": "rl_vs_checkpoint",
}


@dataclass
class MatchSpec:
    index: int
    mode: str
    category: str
    rl_seat: int
    deterministic: bool
    temperature: float
    seed: int


class RecordWorkerClient:
    """Manages a single Node.js recordWorker.ts subprocess for full-game recording."""

    def __init__(
        self,
        player_count: int,
        seed: int,
        server_dir: Path = _SERVER_DIR,
        encoder_version: int = 1,
    ) -> None:
        if int(encoder_version) not in (1, 2):
            raise ValueError(f"encoder_version must be 1 or 2, got {encoder_version}")

        node_exe = shutil.which("node")
        if node_exe is None:
            raise FileNotFoundError(
                "Could not find 'node' executable in PATH. Ensure Node.js is installed and on PATH."
            )

        worker_script = server_dir / "ai-training" / "recordWorker.ts"
        if not worker_script.is_file():
            raise FileNotFoundError(f"recordWorker.ts not found at {worker_script}")

        self.player_count = int(player_count)
        self.server_dir = server_dir
        self.encoder_version = int(encoder_version)
        self._closed = False

        cmd = [
            node_exe,
            "-r",
            "ts-node/register/transpile-only",
            "ai-training/recordWorker.ts",
            "--players",
            str(self.player_count),
            "--seed",
            str(int(seed)),
            "--encoder-version",
            str(self.encoder_version),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=65536,
        )
        if self.proc.stdin is None or self.proc.stdout is None or self.proc.stderr is None:
            raise RuntimeError("RecordWorker: failed to attach stdio pipes")

        self.stdin: BinaryIO = self.proc.stdin
        self.stdout: BinaryIO = self.proc.stdout
        self.stderr: BinaryIO = self.proc.stderr

        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="agot-record-worker-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        try:
            self._send(_CMD_INFO)
            info = self._read_json_frame()
            self.num_regions = int(info["numRegions"])
            self.region_feat_dim = int(info["regionFeatDim"])
            self.global_feat_dim = int(info["globalFeatDim"])
            self.action_dim = int(info["actionDim"])
            self.region_ids: list[str] = [str(r) for r in info["regionIds"]]
            self.house_ids: list[str] = [str(h) for h in info["houseIds"]]
            self.adjacency: np.ndarray = np.asarray(info["adjacency"], dtype=np.float32)

            if int(info["playerCount"]) != self.player_count:
                raise RuntimeError(
                    f"Worker playerCount={info['playerCount']} != {self.player_count}"
                )
            if "encoderVersion" in info and int(info["encoderVersion"]) != self.encoder_version:
                raise RuntimeError(
                    f"Worker encoderVersion={info['encoderVersion']} != requested {self.encoder_version}"
                )

            self._region_elems = self.num_regions * self.region_feat_dim
            self._region_bytes = 4 * self._region_elems
            self._global_elems = self.global_feat_dim
            self._global_bytes = 4 * self._global_elems
            self._mask_elems = self.action_dim
            self._payload_bytes = self._region_bytes + self._global_bytes + self._mask_elems
        except Exception:
            self.close()
            raise

    def _drain_stderr(self) -> None:
        try:
            while True:
                line = self.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(text)
        except Exception:
            pass

    def _build_error(self, exc: Exception) -> RuntimeError:
        rc = self.proc.poll()
        if rc is None:
            try:
                rc = self.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                rc = None
        self._stderr_thread.join(timeout=0.2)
        stderr_tail = "\n".join(self._stderr_lines) if self._stderr_lines else "<empty>"
        return RuntimeError(
            f"RecordWorker failed (pid={self.proc.pid}, returncode={rc}): {exc}\n"
            f"--- worker stderr (last {len(self._stderr_lines)} lines) ---\n{stderr_tail}"
        )

    def _send(self, data: bytes) -> None:
        try:
            self.stdin.write(data)
            self.stdin.flush()
        except Exception as exc:
            raise self._build_error(exc) from exc

    def _read_json_frame(self) -> dict[str, Any]:
        try:
            header = read_exact(self.stdout, 4)
            (json_len,) = _UINT32_LE.unpack(header)
            if json_len == 0 or json_len > _MAX_JSON_FRAME_BYTES:
                raise ValueError(
                    f"Invalid JSON frame length {json_len} (raw header={header!r}); "
                    "worker stdout may contain unexpected non-protocol output."
                )
            json_bytes = read_exact(self.stdout, json_len)
            return json.loads(json_bytes.decode("utf-8"))
        except Exception as exc:
            raise self._build_error(exc) from exc

    def _read_obs_frame(self) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        meta = self._read_json_frame()
        try:
            payload = read_exact(self.stdout, self._payload_bytes)
        except Exception as exc:
            raise self._build_error(exc) from exc

        reg = np.frombuffer(
            payload, dtype=_FLOAT32_LE, count=self._region_elems, offset=0
        ).reshape(self.num_regions, self.region_feat_dim).copy()
        glob = np.frombuffer(
            payload, dtype=_FLOAT32_LE, count=self._global_elems, offset=self._region_bytes
        ).copy()
        mask = np.frombuffer(
            payload,
            dtype=np.uint8,
            count=self._mask_elems,
            offset=self._region_bytes + self._global_bytes,
        ).copy()
        return meta, reg, glob, mask

    def reset(
        self, seed: int, seat_names: Optional[list[str]] = None
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        payload: dict[str, Any] = {"cmd": "reset", "seed": int(seed)}
        if seat_names is not None:
            payload["seatNames"] = seat_names
        cmd = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._send(cmd)
        return self._read_obs_frame()

    def step(self, action: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        cmd = (json.dumps({"cmd": "step", "action": int(action)}, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        self._send(cmd)
        return self._read_obs_frame()

    def export_game(self) -> dict[str, Any]:
        self._send(_CMD_EXPORT)
        return self._read_json_frame()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.poll() is None:
                try:
                    self.stdin.write(_CMD_CLOSE)
                    self.stdin.flush()
                except Exception:
                    pass
            try:
                self.stdin.close()
            except Exception:
                pass
            if self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=1.0)
        finally:
            for stream in (self.stdout, self.stderr):
                try:
                    stream.close()
                except Exception:
                    pass
            self._stderr_thread.join(timeout=0.2)

    def __enter__(self) -> RecordWorkerClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def _resolve_input_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (_SERVER_DIR / p).resolve()


def _resolve_output_dir(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    # Anchor repo-relative defaults like "ai-training/replays" to server root when invoked elsewhere
    if (_SERVER_DIR / "ai-training").is_dir() and raw.replace("\\", "/").startswith("ai-training"):
        return (_SERVER_DIR / p).resolve()
    return p.resolve()


def _format_checkpoint_label(ckpt_path: Path) -> str:
    ckpt_dir = (_SERVER_DIR / "ai-training" / "checkpoints").resolve()
    resolved = ckpt_path.resolve()
    try:
        return resolved.relative_to(ckpt_dir).as_posix()
    except ValueError:
        return resolved.name


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":") if path.name == "local-entire-game.json" else None, indent=None if path.name == "local-entire-game.json" else 2)
    os.replace(str(tmp), str(path))


def _slice_obs_for_model(
    model: AgotGraphPolicyValueNet,
    reg: np.ndarray,
    glob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if model.region_feat_dim < reg.shape[-1]:
        reg = reg[:, : model.region_feat_dim]
    elif model.region_feat_dim > reg.shape[-1]:
        raise ValueError(
            f"Model expects region_feat_dim={model.region_feat_dim}, worker produced {reg.shape[-1]}"
        )
    if model.global_feat_dim < glob.shape[-1]:
        glob = glob[: model.global_feat_dim]
    elif model.global_feat_dim > glob.shape[-1]:
        raise ValueError(
            f"Model expects global_feat_dim={model.global_feat_dim}, worker produced {glob.shape[-1]}"
        )
    return np.ascontiguousarray(reg[None, ...]), np.ascontiguousarray(glob[None, ...])


@torch.no_grad()
def _eval_model_values(
    model: AgotGraphPolicyValueNet,
    reg: np.ndarray,
    glob: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
) -> list[float]:
    reg_batch, glob_batch = _slice_obs_for_model(model, reg, glob)
    reg_t = torch.from_numpy(reg_batch).to(device)
    glob_t = torch.from_numpy(glob_batch).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask[None, ...])).to(device)
    _, values = model(reg_t, glob_t, mask_t)
    return [float(x) for x in values[0].detach().cpu().tolist()]


@torch.no_grad()
def _select_model_action(
    model: AgotGraphPolicyValueNet,
    reg: np.ndarray,
    glob: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    deterministic: bool,
    temperature: float,
) -> tuple[int, list[float]]:
    reg_batch, glob_batch = _slice_obs_for_model(model, reg, glob)
    reg_t = torch.from_numpy(reg_batch).to(device)
    glob_t = torch.from_numpy(glob_batch).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask[None, ...])).to(device)

    logits, values = model(reg_t, glob_t, mask_t)
    if not deterministic and temperature != 1.0:
        logits = (logits / temperature).masked_fill(mask_t == 0, _MASK_LOGIT_FILL)

    if deterministic:
        action = int(logits.argmax(dim=-1).item())
    else:
        action = int(Categorical(logits=logits).sample().item())

    if mask[action] == 0:
        legal = np.flatnonzero(mask > 0)
        if len(legal) == 0:
            raise RuntimeError("No legal actions available in action_mask")
        action = int(legal[0])

    vals = [float(x) for x in values[0].detach().cpu().tolist()]
    return action, vals


def _build_match_plan(args: argparse.Namespace, player_count: int) -> list[MatchSpec]:
    base_seed = int(args.seed)
    plan: list[MatchSpec] = []

    if args.mode == "showcase":
        idx = 0
        # P x vs_heuristic rotating seats (deterministic)
        for s in range(player_count):
            idx += 1
            plan.append(
                MatchSpec(
                    index=idx,
                    mode="vs_heuristic",
                    category=_MODE_TO_CATEGORY["vs_heuristic"],
                    rl_seat=s,
                    deterministic=True,
                    temperature=1.0,
                    seed=base_seed + idx * 1009,
                )
            )
        # P x vs_macro rotating seats (deterministic)
        for s in range(player_count):
            idx += 1
            plan.append(
                MatchSpec(
                    index=idx,
                    mode="vs_macro",
                    category=_MODE_TO_CATEGORY["vs_macro"],
                    rl_seat=s,
                    deterministic=True,
                    temperature=1.0,
                    seed=base_seed + idx * 1009,
                )
            )
        # 3x mirror (stochastic temperature 0.7 for diverse mirror matches)
        for _ in range(3):
            idx += 1
            plan.append(
                MatchSpec(
                    index=idx,
                    mode="mirror",
                    category=_MODE_TO_CATEGORY["mirror"],
                    rl_seat=0,
                    deterministic=False,
                    temperature=0.7,
                    seed=base_seed + idx * 1009,
                )
            )
        # 3x vs_random rotating Baratheon / Lannister / Stark (deterministic)
        for s in range(player_count):
            idx += 1
            plan.append(
                MatchSpec(
                    index=idx,
                    mode="vs_random",
                    category=_MODE_TO_CATEGORY["vs_random"],
                    rl_seat=s,
                    deterministic=True,
                    temperature=1.0,
                    seed=base_seed + idx * 1009,
                )
            )
        return plan

    num_games = max(1, int(args.games))
    mode = str(args.mode)
    for idx in range(1, num_games + 1):
        det = bool(args.deterministic)
        temp = 0.7 if (mode == "mirror" and not det) else 1.0
        plan.append(
            MatchSpec(
                index=idx,
                mode=mode,
                category=_MODE_TO_CATEGORY[mode],
                rl_seat=(idx - 1) % player_count,
                deterministic=det,
                temperature=temp,
                seed=base_seed + idx * 1009,
            )
        )
    return plan


def _build_seat_metadata(
    spec: MatchSpec,
    house_ids: list[str],
    ckpt_label: str,
    opp_label: Optional[str],
) -> tuple[list[str], dict[str, str], str]:
    p = len(house_ids)
    seat_names: list[str] = []
    seat_controllers: dict[str, str] = {}

    if spec.mode == "mirror":
        for i, hid in enumerate(house_ids):
            seat_names.append(f"RL_{hid.capitalize()}")
            seat_controllers[hid] = f"rl ({ckpt_label})"
        title = f"RL Mirror #{spec.index} ({ckpt_label})"
        return seat_names, seat_controllers, title

    opp_counter = 0
    for i, hid in enumerate(house_ids):
        if i == spec.rl_seat:
            seat_names.append("RL_Bot")
            seat_controllers[hid] = f"rl ({ckpt_label})"
        else:
            opp_counter += 1
            if spec.mode == "vs_heuristic":
                seat_names.append(f"Heuristic_{opp_counter}")
                seat_controllers[hid] = "heuristic"
            elif spec.mode == "vs_macro":
                seat_names.append(f"MacroDefense_{opp_counter}")
                seat_controllers[hid] = "macro_defense"
            elif spec.mode == "vs_random":
                seat_names.append(f"Random_{opp_counter}")
                seat_controllers[hid] = "random"
            elif spec.mode == "vs_checkpoint":
                seat_names.append(f"Opponent_{opp_counter}")
                seat_controllers[hid] = f"rl ({opp_label or 'opponent'})"
            else:
                raise ValueError(f"Unsupported mode: {spec.mode}")

    rl_house_cap = house_ids[spec.rl_seat].capitalize()
    if spec.mode == "vs_heuristic":
        title = f"RL ({rl_house_cap}) vs HeuristicBot"
    elif spec.mode == "vs_macro":
        title = f"RL ({rl_house_cap}) vs MacroDefenseBot"
    elif spec.mode == "vs_random":
        title = f"RL ({rl_house_cap}) vs RandomBot"
    elif spec.mode == "vs_checkpoint":
        title = f"RL ({rl_house_cap}: {ckpt_label}) vs {opp_label or 'Opponent'}"
    else:
        title = f"RL Match #{spec.index}"
    return seat_names, seat_controllers, title


def _allocate_match_dir(out_dir: Path, spec: MatchSpec, house_ids: list[str]) -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if spec.mode == "mirror":
        slug = "rl_mirror"
    else:
        house_short = house_ids[spec.rl_seat][:3]
        slug = f"rl_{house_short}_{spec.mode}"
    base_id = f"{stamp}_{spec.index:02d}_{slug}"
    candidate = out_dir / base_id
    suffix = 2
    while candidate.exists():
        candidate = out_dir / f"{base_id}_{suffix}"
        suffix += 1
    return candidate.name, candidate


def _make_value_entry(
    header: dict[str, Any],
    house_ids: list[str],
    values: list[float],
) -> dict[str, Any]:
    cp = int(header["currentPlayer"])
    acting_house = house_ids[cp] if 0 <= cp < len(house_ids) else house_ids[0]
    log_count = int(header.get("logCount", 0))
    return {
        "logIndex": max(0, log_count - 1),
        "round": int(header["rounds"]),
        "step": int(header["episodeSteps"]),
        "actingHouse": acting_house,
        "values": {house_ids[k]: float(values[k]) for k in range(len(house_ids))},
    }


def record_single_match(
    worker: RecordWorkerClient,
    spec: MatchSpec,
    model: AgotGraphPolicyValueNet,
    opponent_model: Optional[AgotGraphPolicyValueNet],
    ckpt_label: str,
    opp_label: Optional[str],
    device: torch.device,
    out_dir: Path,
    max_steps: int = 5000,
) -> dict[str, Any]:
    house_ids = worker.house_ids
    p = worker.player_count
    rng = np.random.default_rng(spec.seed)
    torch.manual_seed(spec.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(spec.seed)

    seat_names, seat_controllers, title = _build_seat_metadata(
        spec, house_ids, ckpt_label, opp_label
    )

    t0 = time.perf_counter()
    header, reg, glob, mask = worker.reset(seed=spec.seed, seat_names=seat_names)

    value_timeline: list[dict[str, Any]] = []
    init_vals = _eval_model_values(model, reg, glob, mask, device)
    value_timeline.append(_make_value_entry(header, house_ids, init_vals))
    last_recorded_log_count = int(header.get("logCount", 0))

    steps_taken = 0
    while not bool(header["done"]):
        if steps_taken >= max_steps:
            raise RuntimeError(
                f"Match {spec.index} ({spec.mode}) exceeded max_steps={max_steps} at round={header['rounds']}"
            )
        steps_taken += 1

        cp = int(header["currentPlayer"])
        is_rl_turn = spec.mode == "mirror" or cp == spec.rl_seat

        if is_rl_turn:
            action, _ = _select_model_action(
                model=model,
                reg=reg,
                glob=glob,
                mask=mask,
                device=device,
                deterministic=spec.deterministic,
                temperature=spec.temperature,
            )
        elif spec.mode == "vs_heuristic":
            act_arr = select_heuristic_actions(
                region_obs=reg[None, ...],
                global_obs=glob[None, ...],
                action_mask=mask[None, ...],
                current_player=np.array([cp], dtype=np.int64),
                player_count=p,
                rng=rng,
                adjacency=worker.adjacency,
            )
            action = int(act_arr[0])
        elif spec.mode == "vs_macro":
            act_arr = select_macro_defense_actions(
                region_obs=reg[None, ...],
                global_obs=glob[None, ...],
                action_mask=mask[None, ...],
                current_player=np.array([cp], dtype=np.int64),
                player_count=p,
                rng=rng,
                adjacency=worker.adjacency,
            )
            action = int(act_arr[0])
        elif spec.mode == "vs_random":
            act_arr = sample_uniform_legal_actions(mask[None, ...], rng)
            action = int(act_arr[0])
        elif spec.mode == "vs_checkpoint":
            if opponent_model is None:
                raise RuntimeError("vs_checkpoint requires opponent_model")
            action, _ = _select_model_action(
                model=opponent_model,
                reg=reg,
                glob=glob,
                mask=mask,
                device=device,
                deterministic=spec.deterministic,
                temperature=spec.temperature,
            )
        else:
            raise ValueError(f"Unsupported mode: {spec.mode}")

        header, reg, glob, mask = worker.step(action)
        log_count = int(header.get("logCount", 0))
        done = bool(header["done"])

        if done or log_count != last_recorded_log_count:
            vals = _eval_model_values(model, reg, glob, mask, device)
            value_timeline.append(_make_value_entry(header, house_ids, vals))
            last_recorded_log_count = log_count

    export_data = worker.export_game()
    elapsed_sec = time.perf_counter() - t0

    match_id, match_dir = _allocate_match_dir(out_dir, spec, house_ids)
    match_dir.mkdir(parents=True, exist_ok=True)
    game_path = match_dir / "local-entire-game.json"
    meta_path = match_dir / "meta.json"

    winner_house_id = export_data.get("winnerHouseId")
    rounds = int(export_data.get("rounds", header["rounds"]))
    win_type = export_data.get("winType")
    final_standings = export_data.get("finalStandings", [])
    episode_steps = int(header["episodeSteps"])

    meta: dict[str, Any] = {
        "id": match_id,
        "title": title,
        "category": spec.category,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "playerCount": p,
        "checkpoint": ckpt_label,
        "deterministic": bool(spec.deterministic),
        "seatControllers": seat_controllers,
        "winner": winner_house_id,
        "winType": win_type,
        "rounds": rounds,
        "episodeSteps": episode_steps,
        "finalStandings": final_standings,
        "valueTimeline": value_timeline,
    }
    if opp_label is not None and spec.mode == "vs_checkpoint":
        meta["opponentCheckpoint"] = opp_label

    _write_json_atomic(game_path, export_data["serializedGame"])
    _write_json_atomic(meta_path, meta)

    return {
        "id": match_id,
        "title": title,
        "category": spec.category,
        "createdAt": meta["createdAt"],
        "playerCount": p,
        "checkpoint": ckpt_label,
        "deterministic": bool(spec.deterministic),
        "seatControllers": seat_controllers,
        "winner": winner_house_id,
        "winType": win_type,
        "rounds": rounds,
        "episodeSteps": episode_steps,
        "finalStandings": final_standings,
        "valuePoints": len(value_timeline),
        "logCount": int(header.get("logCount", 0)),
        "elapsedSec": round(elapsed_sec, 3),
        "matchDir": str(match_dir),
        "metaPath": str(meta_path),
        "gamePath": str(game_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record complete Swords & Ravens RL matches with value timeline telemetry."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ai-training/checkpoints/3p_4070ti_v2/latest.pt",
        help="Path to primary trained .pt checkpoint.",
    )
    parser.add_argument(
        "--opponent-ckpt",
        type=str,
        default=None,
        help="Optional opponent .pt checkpoint (required for --mode vs_checkpoint).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="showcase",
        choices=["showcase", "vs_heuristic", "vs_macro", "mirror", "vs_random", "vs_checkpoint"],
        help="Matchup mode to record.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=3,
        help="Number of games to record (ignored in showcase mode).",
    )
    parser.add_argument("--players", type=int, default=3, choices=[3, 4, 5, 6])
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic argmax policy (recommended for vs_heuristic and vs_random).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ai-training/replays",
        help="Output directory where <match_id>/ folders are written.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout instead of human-readable text.",
    )
    return parser.parse_args()


def _validate_model_dimensions(
    ckpt: dict[str, Any], worker: RecordWorkerClient, label: str
) -> None:
    cfg = ckpt["config"]
    for name, ckpt_val, env_val in (
        ("player_count", int(cfg["player_count"]), worker.player_count),
        ("num_regions", int(cfg["num_regions"]), worker.num_regions),
        ("action_dim", int(cfg["action_dim"]), worker.action_dim),
    ):
        if ckpt_val != env_val:
            raise ValueError(
                f"{label} config mismatch for {name}: checkpoint={ckpt_val}, env={env_val}"
            )
    for name, ckpt_val, env_val in (
        ("region_feat_dim", int(cfg["region_feat_dim"]), worker.region_feat_dim),
        ("global_feat_dim", int(cfg["global_feat_dim"]), worker.global_feat_dim),
    ):
        if ckpt_val > env_val:
            raise ValueError(
                f"{label} config mismatch for {name}: checkpoint={ckpt_val} > worker={env_val}"
            )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt_path = _resolve_input_path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = _resolve_output_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = build_model_from_checkpoint(ckpt_path, device)
    ckpt_players = int(ckpt["config"]["player_count"])
    if ckpt_players != args.players:
        raise ValueError(
            f"Checkpoint {ckpt_path} was trained for {ckpt_players}P, but --players {args.players} was requested."
        )
    encoder_version = int(ckpt["config"].get("encoder_version", 1))
    ckpt_label = _format_checkpoint_label(ckpt_path)

    opponent_model: Optional[AgotGraphPolicyValueNet] = None
    opp_ckpt: Optional[dict[str, Any]] = None
    opp_label: Optional[str] = None
    if args.mode == "vs_checkpoint":
        if not args.opponent_ckpt:
            raise ValueError("--opponent-ckpt is required when --mode vs_checkpoint is selected.")
        opp_path = _resolve_input_path(args.opponent_ckpt)
        if not opp_path.is_file():
            raise FileNotFoundError(f"Opponent checkpoint not found: {opp_path}")
        opponent_model, opp_ckpt = build_model_from_checkpoint(opp_path, device)
        encoder_version = max(encoder_version, int(opp_ckpt["config"].get("encoder_version", 1)))
        opp_label = _format_checkpoint_label(opp_path)

    plan = _build_match_plan(args, args.players)
    log_stream = sys.stderr if args.json else sys.stdout

    print(
        f"[AGoT Recorder] mode={args.mode} | matches={len(plan)} | players={args.players}P | "
        f"encoder=v{encoder_version} | ckpt={ckpt_label} | device={device} | out={out_dir}",
        file=log_stream,
        flush=True,
    )

    recorded: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    with RecordWorkerClient(
        player_count=args.players,
        seed=args.seed,
        encoder_version=encoder_version,
    ) as worker:
        _validate_model_dimensions(ckpt, worker, "Primary checkpoint")
        if opp_ckpt is not None:
            _validate_model_dimensions(opp_ckpt, worker, "Opponent checkpoint")

        for spec in plan:
            summary = record_single_match(
                worker=worker,
                spec=spec,
                model=model,
                opponent_model=opponent_model,
                ckpt_label=ckpt_label,
                opp_label=opp_label,
                device=device,
                out_dir=out_dir,
            )
            recorded.append(summary)
            standings_str = ", ".join(
                f"{s['houseId'][:3].upper()}:{s['victoryPoints']}VP"
                for s in summary["finalStandings"]
            )
            print(
                f"  [{spec.index}/{len(plan)}] {summary['id']} | winner={summary['winner']} "
                f"({summary['winType']}, R{summary['rounds']}, {summary['episodeSteps']} steps, "
                f"{summary['logCount']} logs, {summary['valuePoints']} valPts) [{standings_str}] "
                f"({summary['elapsedSec']:.2f}s)",
                file=log_stream,
                flush=True,
            )

    total_sec = time.perf_counter() - t_all
    if args.json:
        payload = {
            "ok": True,
            "mode": args.mode,
            "playerCount": int(args.players),
            "checkpoint": ckpt_label,
            "outDir": str(out_dir),
            "count": len(recorded),
            "elapsedSec": round(total_sec, 3),
            "matches": recorded,
        }
        print(json.dumps(payload, indent=2), flush=True)
    else:
        print(
            f"\n[AGoT Recorder] Completed {len(recorded)} match(es) in {total_sec:.2f}s -> {out_dir}"
        )


if __name__ == "__main__":
    main()
