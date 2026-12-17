from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO, Callable, Optional, Sequence, Union

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agot_env import read_exact
from eval_bot import sample_uniform_legal_actions
from heuristic_bot import select_heuristic_actions
from macro_defense_bot import select_macro_defense_actions
from model import AgotGraphPolicyValueNet

_UINT32_LE = struct.Struct("<I")
_FLOAT32_LE = np.dtype("<f4")
_MAX_JSON_FRAME_BYTES = 64 * 1024 * 1024

# Strategic/tactical MicroPhases where MCTS lookahead matters most;
# rare trivial/tie-break phases fall back to fast raw policy unless --all-phases is set.
DEFAULT_MCTS_SEARCH_PHASES: tuple[int, ...] = (
    0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 22
)

VALID_CONTROLLERS = frozenset(
    {"mcts", "raw_self", "checkpoint", "macro_defense", "heuristic", "random"}
)


def resolve_input_path(raw: str) -> Path:
    """Resolve a user-supplied path against cwd first, then the server root."""
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (_SERVER_DIR / p).resolve()


def resolve_output_dir(raw: str) -> Path:
    """Resolve an output directory, anchoring repo-relative 'ai-training/...' paths to server root."""
    p = Path(raw)
    if p.is_absolute():
        return p
    if (_SERVER_DIR / "ai-training").is_dir() and raw.replace("\\", "/").startswith("ai-training"):
        return (_SERVER_DIR / p).resolve()
    return p.resolve()


def format_checkpoint_label(ckpt_path: Path) -> str:
    """Format a compact display label relative to ai-training/checkpoints when possible."""
    ckpt_dir = (_SERVER_DIR / "ai-training" / "checkpoints").resolve()
    resolved = ckpt_path.resolve()
    try:
        return resolved.relative_to(ckpt_dir).as_posix()
    except ValueError:
        return resolved.name


def write_frame(
    stream: BinaryIO,
    meta: dict[str, Any],
    payload: Union[bytes, bytearray, memoryview] = b"",
) -> None:
    """Write one binary-framed message: [uint32 LE json_len][utf8 json][payload]."""
    json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = _UINT32_LE.pack(len(json_bytes))
    if payload:
        payload_bytes = payload if isinstance(payload, (bytes, bytearray)) else bytes(payload)
        frame = header + json_bytes + payload_bytes
    else:
        frame = header + json_bytes
    stream.write(frame)
    stream.flush()


def read_frame(
    stream: BinaryIO,
    expected_payload_fn: Callable[[dict[str, Any]], int],
) -> tuple[dict[str, Any], bytes]:
    """Read one binary-framed message: [uint32 LE json_len][utf8 json][payload]."""
    header = read_exact(stream, 4)
    (json_len,) = _UINT32_LE.unpack(header)
    if json_len == 0 or json_len > _MAX_JSON_FRAME_BYTES:
        raise ValueError(
            f"Invalid JSON frame length {json_len} (raw header={header!r}); "
            "worker stdout may contain unexpected non-protocol output."
        )
    json_bytes = read_exact(stream, json_len)
    meta = json.loads(json_bytes.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Expected JSON object frame header, got {type(meta).__name__}")
    payload_len = int(expected_payload_fn(meta))
    if payload_len < 0:
        raise ValueError(f"expected_payload_fn returned negative byte count {payload_len}")
    payload = read_exact(stream, payload_len) if payload_len > 0 else b""
    return meta, payload


@dataclass
class MctsSearchConfig:
    """Search hyperparameters sent via `search_start` to mctsWorker.ts."""

    sims: int = 32
    c_puct: float = 1.5
    max_depth: int = 24
    leaf_batch: int = 4
    temperature: float = 0.0
    dirichlet_alpha: float = 0.0
    dirichlet_eps: float = 0.0
    fpu_reduction: float = 0.1
    search_mode: str = "puct"
    top_k: int = 6
    horizon: int = 20
    rollouts_per_action: int = 1
    sim_rollouts_on_hidden: int = 2
    pikl_temp: float = 0.08
    rollout_sample_temp: float = 0.5
    use_crn: bool = True
    use_combat_solver: bool = True

    def __post_init__(self) -> None:
        if self.search_mode not in ("puct", "lookahead"):
            raise ValueError(
                f"search_mode must be 'puct' or 'lookahead', got {self.search_mode!r}"
            )

    def to_command(self) -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "cmd": "search_start",
            "sims": int(self.sims),
            "cPuct": float(self.c_puct),
            "maxDepth": int(self.max_depth),
            "leafBatch": int(self.leaf_batch),
            "temperature": float(self.temperature),
            "dirichletAlpha": float(self.dirichlet_alpha),
            "dirichletEps": float(self.dirichlet_eps),
            "fpuReduction": float(self.fpu_reduction),
        }
        if self.search_mode == "lookahead":
            cmd.update(
                {
                    "searchMode": "lookahead",
                    "topK": int(self.top_k),
                    "horizon": int(self.horizon),
                    "rolloutsPerAction": int(self.rollouts_per_action),
                    "simRolloutsOnHidden": int(self.sim_rollouts_on_hidden),
                    "piklTemp": float(self.pikl_temp),
                    "rolloutSampleTemp": float(self.rollout_sample_temp),
                    "useCrn": bool(self.use_crn),
                    "useCombatSolver": bool(self.use_combat_solver),
                }
            )
        return cmd

    def describe(self) -> str:
        if self.search_mode == "lookahead":
            return (
                f"mode=lookahead, top_k={self.top_k}, horizon={self.horizon}, "
                f"rollouts_per_action={self.rollouts_per_action}, "
                f"sim_rollouts_on_hidden={self.sim_rollouts_on_hidden}, "
                f"pikl_temp={self.pikl_temp}, rollout_sample_temp={self.rollout_sample_temp}, "
                f"crn={'ON' if self.use_crn else 'OFF'}, "
                f"combat_eq={'ON' if self.use_combat_solver else 'OFF'}"
            )
        return (
            f"mode=puct, sims={self.sims}, c_puct={self.c_puct}, max_depth={self.max_depth}, "
            f"leaf_batch={self.leaf_batch}, fpu={self.fpu_reduction}"
        )

    @classmethod
    def from_any(cls, cfg: Union[MctsSearchConfig, dict[str, Any]]) -> MctsSearchConfig:
        if isinstance(cfg, MctsSearchConfig):
            return cfg
        return cls(
            sims=int(cfg.get("sims", 32)),
            c_puct=float(cfg.get("cPuct", cfg.get("c_puct", 1.5))),
            max_depth=int(cfg.get("maxDepth", cfg.get("max_depth", 24))),
            leaf_batch=int(cfg.get("leafBatch", cfg.get("leaf_batch", 4))),
            temperature=float(cfg.get("temperature", 0.0)),
            dirichlet_alpha=float(cfg.get("dirichletAlpha", cfg.get("dirichlet_alpha", 0.0))),
            dirichlet_eps=float(cfg.get("dirichletEps", cfg.get("dirichlet_eps", 0.0))),
            fpu_reduction=float(cfg.get("fpuReduction", cfg.get("fpu_reduction", 0.1))),
            search_mode=str(cfg.get("searchMode", cfg.get("search_mode", "puct"))),
            top_k=int(cfg.get("topK", cfg.get("top_k", 6))),
            horizon=int(cfg.get("horizon", 20)),
            rollouts_per_action=int(
                cfg.get("rolloutsPerAction", cfg.get("rollouts_per_action", 1))
            ),
            sim_rollouts_on_hidden=int(
                cfg.get("simRolloutsOnHidden", cfg.get("sim_rollouts_on_hidden", 2))
            ),
            pikl_temp=float(cfg.get("piklTemp", cfg.get("pikl_temp", 0.08))),
            rollout_sample_temp=float(
                cfg.get("rolloutSampleTemp", cfg.get("rollout_sample_temp", 0.5))
            ),
            use_crn=bool(cfg.get("useCrn", cfg.get("use_crn", True))),
            use_combat_solver=bool(
                cfg.get("useCombatSolver", cfg.get("use_combat_solver", True))
            ),
        )


def add_lookahead_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register shared Cicero-style Lookahead search CLI arguments."""
    parser.add_argument(
        "--search-mode",
        type=str,
        default="puct",
        choices=["puct", "lookahead"],
        help="Search algorithm: 'puct' tree search or 'lookahead' Top-K horizon rollouts + piKL.",
    )
    parser.add_argument("--top-k", type=int, default=6, help="Lookahead Top-K root candidate actions.")
    parser.add_argument("--horizon", type=int, default=20, help="Lookahead rollout horizon in micro-steps.")
    parser.add_argument(
        "--rollouts-per-action",
        type=int,
        default=1,
        help="Rollouts per candidate action on deterministic/open nodes.",
    )
    parser.add_argument(
        "--sim-rollouts-on-hidden",
        type=int,
        default=2,
        help="Rollouts per candidate action on hidden-information nodes (planning/cards/bids).",
    )
    parser.add_argument(
        "--pikl-temp",
        type=float,
        default=0.08,
        help="piKL regularization temperature blending prior policy with rollout values.",
    )
    parser.add_argument(
        "--rollout-sample-temp",
        type=float,
        default=0.5,
        help="Policy sampling temperature used during lookahead rollout playouts.",
    )
    parser.add_argument(
        "--no-crn",
        action="store_true",
        help="Disable paired Common Random Numbers (CRN) across Lookahead candidate actions.",
    )
    parser.add_argument(
        "--no-combat-solver",
        action="store_true",
        help="Disable Cicero 7x7 combat piKL-Hedge equilibrium solver on ChooseHouseCardGameState.",
    )


@dataclass
class MctsGameSpec:
    """Specification for a single coordinated game across P seats."""

    game_index: int
    seed: int
    seat_controllers: list[str]
    seat_names: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None


@dataclass
class MctsSample:
    """Root MCTS training/telemetry sample emitted on search_done."""

    game_index: int
    round: int
    step: int
    current_player: int
    micro_phase: int
    region_obs: np.ndarray   # (R, F_r) float32
    global_obs: np.ndarray   # (F_g,) float32
    action_mask: np.ndarray  # (A,) uint8
    pi_mcts: np.ndarray      # (A,) float32
    root_q: np.ndarray       # (P,) float32
    best_action: int


class MctsWorkerClient:
    """Manages one ai-training/mctsWorker.ts subprocess over the uniform binary frame protocol."""

    def __init__(
        self,
        player_count: int = 3,
        encoder_version: int = 2,
        seed: int = 42,
        server_dir: Path = _SERVER_DIR,
        worker_id: int = 0,
        cmd: Optional[list[str]] = None,
    ) -> None:
        if int(encoder_version) not in (1, 2):
            raise ValueError(f"encoder_version must be 1 or 2, got {encoder_version}")

        self.player_count = int(player_count)
        self.encoder_version = int(encoder_version)
        self.seed = int(seed)
        self.server_dir = Path(server_dir)
        self.worker_id = int(worker_id)
        self._closed = False
        self.is_closing = False
        self._write_lock = threading.Lock()

        if cmd is None:
            node_exe = shutil.which("node")
            if node_exe is None:
                raise FileNotFoundError(
                    "Could not find 'node' executable in PATH. Ensure Node.js is installed and on PATH."
                )
            worker_script = self.server_dir / "ai-training" / "mctsWorker.ts"
            if not worker_script.is_file():
                raise FileNotFoundError(f"mctsWorker.ts not found at {worker_script}")
            cmd = [
                node_exe,
                "-r",
                "ts-node/register/transpile-only",
                "ai-training/mctsWorker.ts",
                "--players",
                str(self.player_count),
                "--encoder-version",
                str(self.encoder_version),
                "--seed",
                str(self.seed),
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
            raise RuntimeError(f"MctsWorker {worker_id}: failed to attach stdio pipes")

        self.stdin: BinaryIO = self.proc.stdin
        self.stdout: BinaryIO = self.proc.stdout
        self.stderr: BinaryIO = self.proc.stderr

        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"agot-mcts-worker-{worker_id}-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        try:
            self.send_frame({"cmd": "info"})
            info, _ = self.recv_frame(lambda _m: 0)
            if "type" in info and info["type"] != "info":
                raise RuntimeError(f"Expected 'info' frame, got {info.get('type')!r}")

            self.info: dict[str, Any] = info
            self.num_regions = int(info["numRegions"])
            self.region_feat_dim = int(info["regionFeatDim"])
            self.global_feat_dim = int(info["globalFeatDim"])
            self.action_dim = int(info["actionDim"])
            self.region_ids: list[str] = [str(r) for r in info["regionIds"]]
            self.house_ids: list[str] = [str(h) for h in info["houseIds"]]
            self.adjacency: np.ndarray = np.asarray(info["adjacency"], dtype=np.float32)

            if int(info["playerCount"]) != self.player_count:
                raise RuntimeError(
                    f"MctsWorker {worker_id}: playerCount={info['playerCount']} != {self.player_count}"
                )
            if "encoderVersion" in info and int(info["encoderVersion"]) != self.encoder_version:
                raise RuntimeError(
                    f"MctsWorker {worker_id}: encoderVersion={info['encoderVersion']} != {self.encoder_version}"
                )

            self._reg_elems = self.num_regions * self.region_feat_dim
            self._reg_bytes = 4 * self._reg_elems
            self._glob_elems = self.global_feat_dim
            self._glob_bytes = 4 * self._glob_elems
            self._mask_elems = self.action_dim
            self._obs_bytes = self._reg_bytes + self._glob_bytes + self._mask_elems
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

    def build_crash_error(self, exc: Exception) -> RuntimeError:
        rc = self.proc.poll()
        if rc is None:
            try:
                rc = self.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                rc = None
        self._stderr_thread.join(timeout=0.2)
        stderr_tail = "\n".join(self._stderr_lines) if self._stderr_lines else "<empty>"
        return RuntimeError(
            f"MctsWorker {self.worker_id} failed (pid={self.proc.pid}, returncode={rc}): {exc}\n"
            f"--- worker stderr (last {len(self._stderr_lines)} lines) ---\n{stderr_tail}"
        )

    def expected_payload_bytes(self, meta: dict[str, Any]) -> int:
        msg_type = meta.get("type")
        if msg_type in ("info", "export"):
            return 0
        if msg_type == "state":
            return self._obs_bytes
        if msg_type == "eval_req":
            batch_size = int(meta["batchSize"])
            if batch_size < 0:
                raise ValueError(f"Negative eval_req batchSize: {batch_size}")
            return batch_size * self._obs_bytes
        if msg_type == "search_done":
            return 4 * self.action_dim
        raise ValueError(f"Unknown mctsWorker frame type: {msg_type!r}")

    def send_frame(
        self,
        meta: dict[str, Any],
        payload: Union[bytes, bytearray, memoryview] = b"",
    ) -> None:
        try:
            with self._write_lock:
                write_frame(self.stdin, meta, payload)
        except Exception as exc:
            raise self.build_crash_error(exc) from exc

    def recv_frame(
        self,
        expected_payload_fn: Optional[Callable[[dict[str, Any]], int]] = None,
    ) -> tuple[dict[str, Any], bytes]:
        fn = expected_payload_fn if expected_payload_fn is not None else self.expected_payload_bytes
        try:
            return read_frame(self.stdout, fn)
        except EOFError:
            if self.is_closing:
                raise
            raise self.build_crash_error(EOFError("Unexpected EOF from mctsWorker stdout"))
        except Exception as exc:
            if self.is_closing:
                raise EOFError("Stream closed during worker shutdown") from exc
            raise self.build_crash_error(exc) from exc

    def decode_state_payload(self, payload: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(payload) != self._obs_bytes:
            raise ValueError(f"Expected state payload {self._obs_bytes} bytes, got {len(payload)}")
        reg = (
            np.frombuffer(payload, dtype=_FLOAT32_LE, count=self._reg_elems, offset=0)
            .reshape(self.num_regions, self.region_feat_dim)
            .copy()
        )
        glob = np.frombuffer(
            payload, dtype=_FLOAT32_LE, count=self._glob_elems, offset=self._reg_bytes
        ).copy()
        mask = np.frombuffer(
            payload,
            dtype=np.uint8,
            count=self._mask_elems,
            offset=self._reg_bytes + self._glob_bytes,
        ).copy()
        return reg, glob, mask

    def decode_eval_req_payload(
        self, payload: bytes, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if batch_size == 0:
            return (
                np.empty((0, self.num_regions, self.region_feat_dim), dtype=_FLOAT32_LE),
                np.empty((0, self.global_feat_dim), dtype=_FLOAT32_LE),
                np.empty((0, self.action_dim), dtype=np.uint8),
            )
        expected = batch_size * self._obs_bytes
        if len(payload) != expected:
            raise ValueError(
                f"Expected eval_req payload {expected} bytes for K={batch_size}, got {len(payload)}"
            )
        reg_bytes = batch_size * self._reg_bytes
        glob_bytes = batch_size * self._glob_bytes
        reg = (
            np.frombuffer(
                payload, dtype=_FLOAT32_LE, count=batch_size * self._reg_elems, offset=0
            )
            .reshape(batch_size, self.num_regions, self.region_feat_dim)
            .copy()
        )
        glob = (
            np.frombuffer(
                payload,
                dtype=_FLOAT32_LE,
                count=batch_size * self._glob_elems,
                offset=reg_bytes,
            )
            .reshape(batch_size, self.global_feat_dim)
            .copy()
        )
        mask = (
            np.frombuffer(
                payload,
                dtype=np.uint8,
                count=batch_size * self._mask_elems,
                offset=reg_bytes + glob_bytes,
            )
            .reshape(batch_size, self.action_dim)
            .copy()
        )
        return reg, glob, mask

    def decode_search_done_payload(self, payload: bytes) -> np.ndarray:
        expected = 4 * self.action_dim
        if len(payload) != expected:
            raise ValueError(f"Expected search_done payload {expected} bytes, got {len(payload)}")
        return np.frombuffer(payload, dtype=_FLOAT32_LE, count=self.action_dim, offset=0).copy()

    def send_reset(self, seed: int, seat_names: Optional[list[str]] = None) -> None:
        self.send_frame(
            {
                "cmd": "reset",
                "seed": int(seed),
                "seatNames": list(seat_names) if seat_names is not None else [],
            }
        )

    def reset(
        self, seed: int, seat_names: Optional[list[str]] = None
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        self.send_reset(seed=seed, seat_names=seat_names)
        meta, payload = self.recv_frame()
        if meta.get("type") != "state":
            raise RuntimeError(f"Expected 'state' after reset, got {meta.get('type')!r}")
        reg, glob, mask = self.decode_state_payload(payload)
        return meta, reg, glob, mask

    def send_step(self, action: int) -> None:
        self.send_frame({"cmd": "step", "action": int(action)})

    def step(self, action: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        self.send_step(action)
        meta, payload = self.recv_frame()
        if meta.get("type") != "state":
            raise RuntimeError(f"Expected 'state' after step, got {meta.get('type')!r}")
        reg, glob, mask = self.decode_state_payload(payload)
        return meta, reg, glob, mask

    def start_search(self, cfg: Union[MctsSearchConfig, dict[str, Any]]) -> None:
        search_cfg = MctsSearchConfig.from_any(cfg)
        self.send_frame(search_cfg.to_command())

    def send_eval_res(self, priors: np.ndarray, values: np.ndarray) -> None:
        priors_le = np.ascontiguousarray(priors, dtype=_FLOAT32_LE)
        values_le = np.ascontiguousarray(values, dtype=_FLOAT32_LE)
        if priors_le.ndim != 2 or priors_le.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected priors shape (K, {self.action_dim}), got {priors_le.shape}"
            )
        if values_le.ndim != 2 or values_le.shape[1] != self.player_count:
            raise ValueError(
                f"Expected values shape (K, {self.player_count}), got {values_le.shape}"
            )
        batch_size = int(priors_le.shape[0])
        if int(values_le.shape[0]) != batch_size:
            raise ValueError(
                f"eval_res batch size mismatch: priors={batch_size} vs values={values_le.shape[0]}"
            )
        payload = priors_le.tobytes() + values_le.tobytes()
        self.send_frame({"cmd": "eval_res", "batchSize": batch_size}, payload)

    def send_export(self) -> None:
        self.send_frame({"cmd": "export"})

    def export_game(self) -> dict[str, Any]:
        self.send_export()
        meta, _ = self.recv_frame()
        if meta.get("type") != "export":
            raise RuntimeError(f"Expected 'export' frame, got {meta.get('type')!r}")
        return meta

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.is_closing = True
        try:
            if self.proc.poll() is None:
                try:
                    with self._write_lock:
                        write_frame(self.stdin, {"cmd": "close"})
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
            self._stderr_thread.join(timeout=0.3)

    def __enter__(self) -> MctsWorkerClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class BatchedGpuEvaluator:
    """
    Batched PyTorch Policy+Value evaluator with CUDA BF16 autocast and automatic
    encoder prefix slicing for backwards compatibility with older checkpoints.
    """

    def __init__(
        self,
        model: AgotGraphPolicyValueNet,
        device: torch.device,
        use_bf16: bool = True,
        warmup: bool = True,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = device
        self.use_bf16 = bool(
            use_bf16
            and device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )
        self.num_regions = int(model.num_regions)
        self.region_feat_dim = int(model.region_feat_dim)
        self.global_feat_dim = int(model.global_feat_dim)
        self.action_dim = int(model.action_dim)
        self.player_count = int(model.player_count)

        if warmup:
            self._warmup()

    def _autocast_ctx(self) -> Any:
        if self.use_bf16:
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
            return torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=True)
        return contextlib.nullcontext()

    @torch.no_grad()
    def _warmup(self) -> None:
        reg = np.zeros((4, self.num_regions, self.region_feat_dim), dtype=np.float32)
        glob = np.zeros((4, self.global_feat_dim), dtype=np.float32)
        mask = np.ones((4, self.action_dim), dtype=np.uint8)
        self.evaluate(reg, glob, mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _slice_batch_obs(
        self,
        region_obs: np.ndarray,
        global_obs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if region_obs.ndim != 3 or region_obs.shape[1] != self.num_regions:
            raise ValueError(
                f"Expected region_obs shape (B, {self.num_regions}, F_r), got {region_obs.shape}"
            )
        if global_obs.ndim != 2:
            raise ValueError(f"Expected global_obs shape (B, F_g), got {global_obs.shape}")
        if region_obs.shape[0] != global_obs.shape[0]:
            raise ValueError(
                f"Batch size mismatch: region_obs={region_obs.shape[0]} vs global_obs={global_obs.shape[0]}"
            )

        if self.region_feat_dim < region_obs.shape[-1]:
            reg_np = np.ascontiguousarray(region_obs[:, :, : self.region_feat_dim])
        elif self.region_feat_dim > region_obs.shape[-1]:
            raise ValueError(
                f"Model expects region_feat_dim={self.region_feat_dim}, env produced {region_obs.shape[-1]}"
            )
        else:
            reg_np = np.ascontiguousarray(region_obs)

        if self.global_feat_dim < global_obs.shape[-1]:
            glob_np = np.ascontiguousarray(global_obs[:, : self.global_feat_dim])
        elif self.global_feat_dim > global_obs.shape[-1]:
            raise ValueError(
                f"Model expects global_feat_dim={self.global_feat_dim}, env produced {global_obs.shape[-1]}"
            )
        else:
            glob_np = np.ascontiguousarray(global_obs)

        return reg_np, glob_np

    @torch.no_grad()
    def _forward_masked(
        self,
        region_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reg_np, glob_np = self._slice_batch_obs(region_obs, global_obs)
        mask_np = np.ascontiguousarray(action_mask, dtype=np.uint8)
        if mask_np.shape != (reg_np.shape[0], self.action_dim):
            raise ValueError(
                f"Expected action_mask shape ({reg_np.shape[0]}, {self.action_dim}), got {mask_np.shape}"
            )

        reg_t = torch.from_numpy(reg_np).to(self.device)
        glob_t = torch.from_numpy(glob_np).to(self.device)
        mask_t = torch.from_numpy(mask_np).to(self.device)

        with self._autocast_ctx():
            logits, values = self.model(reg_t, glob_t, mask_t)

        # Keep masked softmax strictly in float32 for accurate valid prior distributions
        logits_f = logits.float()
        values_f = values.float()
        legal = mask_t > 0
        has_legal = legal.any(dim=-1, keepdim=True)
        masked_logits = logits_f.masked_fill(~legal, float("-inf"))
        safe_logits = torch.where(has_legal, masked_logits, torch.zeros_like(masked_logits))
        priors = torch.softmax(safe_logits, dim=-1)
        priors = priors * legal.to(priors.dtype)
        denom = priors.sum(dim=-1, keepdim=True)
        priors = torch.where(denom > 0, priors / denom.clamp(min=1e-12), priors)
        return masked_logits, priors, values_f

    @torch.no_grad()
    def evaluate(
        self,
        region_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate batched states -> (priors: float32[B, A], values: float32[B, P])."""
        batch_size = int(region_obs.shape[0])
        if batch_size == 0:
            return (
                np.empty((0, self.action_dim), dtype=_FLOAT32_LE),
                np.empty((0, self.player_count), dtype=_FLOAT32_LE),
            )
        _, priors, values = self._forward_masked(region_obs, global_obs, action_mask)
        priors_np = np.ascontiguousarray(priors.cpu().numpy(), dtype=_FLOAT32_LE)
        values_np = np.ascontiguousarray(values.cpu().numpy(), dtype=_FLOAT32_LE)
        return priors_np, values_np

    @torch.no_grad()
    def act(
        self,
        region_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select batched legal actions and return (actions: int64[B], values: float32[B, P])."""
        batch_size = int(region_obs.shape[0])
        if batch_size == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, self.player_count), dtype=_FLOAT32_LE),
            )
        if not deterministic and temperature <= 0.0:
            raise ValueError(f"temperature must be > 0 for stochastic selection, got {temperature}")

        masked_logits, priors, values = self._forward_masked(region_obs, global_obs, action_mask)
        if deterministic:
            actions_np = masked_logits.argmax(dim=-1).cpu().numpy().astype(np.int64, copy=False)
        else:
            if temperature != 1.0:
                legal = torch.from_numpy(np.ascontiguousarray(action_mask > 0)).to(self.device)
                has_legal = legal.any(dim=-1, keepdim=True)
                scaled = (masked_logits / float(temperature)).masked_fill(~legal, float("-inf"))
                safe_scaled = torch.where(has_legal, scaled, torch.zeros_like(scaled))
                probs = torch.softmax(safe_scaled, dim=-1) * legal.to(priors.dtype)
                denom = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(denom > 0, probs / denom.clamp(min=1e-12), probs)
            else:
                probs = priors

            if rng is None:
                actions_np = (
                    torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int64)
                )
            else:
                probs_f64 = probs.cpu().numpy().astype(np.float64, copy=False)
                cdf = np.cumsum(probs_f64, axis=-1)
                cdf[:, -1] = 1.0 + 1e-9
                u = rng.random((batch_size, 1))
                actions_np = np.argmax(cdf > u, axis=-1).astype(np.int64, copy=False)

        for i in range(batch_size):
            if action_mask[i, actions_np[i]] == 0:
                legal_idx = np.flatnonzero(action_mask[i] > 0)
                if len(legal_idx) == 0:
                    raise RuntimeError(f"Row {i} has zero legal actions in action_mask")
                actions_np[i] = int(legal_idx[0])

        values_np = np.ascontiguousarray(values.cpu().numpy(), dtype=_FLOAT32_LE)
        return actions_np, values_np


def validate_model_against_worker(
    model: AgotGraphPolicyValueNet,
    worker: MctsWorkerClient,
    label: str,
) -> None:
    """Validate that a loaded model's dimensions match the live mctsWorker (allowing prefix slicing)."""
    if model.player_count != worker.player_count:
        raise ValueError(
            f"{label} player_count={model.player_count} != worker={worker.player_count}"
        )
    if model.num_regions != worker.num_regions:
        raise ValueError(
            f"{label} num_regions={model.num_regions} != worker={worker.num_regions}"
        )
    if model.action_dim != worker.action_dim:
        raise ValueError(
            f"{label} action_dim={model.action_dim} != worker={worker.action_dim}"
        )
    if model.region_feat_dim > worker.region_feat_dim:
        raise ValueError(
            f"{label} region_feat_dim={model.region_feat_dim} > worker={worker.region_feat_dim}"
        )
    if model.global_feat_dim > worker.global_feat_dim:
        raise ValueError(
            f"{label} global_feat_dim={model.global_feat_dim} > worker={worker.global_feat_dim}"
        )


@dataclass
class _WorkerSlot:
    worker_id: int
    client: MctsWorkerClient
    reader_thread: Optional[threading.Thread] = None
    active: bool = True
    state: str = "idle"  # "idle" | "wait_state" | "searching" | "wait_export"
    game_spec: Optional[MctsGameSpec] = None
    last_state_meta: Optional[dict[str, Any]] = None
    last_reg: Optional[np.ndarray] = None
    last_glob: Optional[np.ndarray] = None
    last_mask: Optional[np.ndarray] = None
    last_root_critic_values: Optional[list[float]] = None
    steps_in_game: int = 0
    searches_in_game: int = 0
    search_depth_sum: float = 0.0
    search_sims_sum: int = 0
    search_ms_sum: float = 0.0
    timeline: list[dict[str, Any]] = field(default_factory=list)
    last_timeline_log_count: int = -1
    last_timeline_step: int = -1
    pending_game_result: Optional[dict[str, Any]] = None
    traj_reg: list[np.ndarray] = field(default_factory=list)
    traj_glob: list[np.ndarray] = field(default_factory=list)
    traj_mask: list[np.ndarray] = field(default_factory=list)
    traj_cp: list[int] = field(default_factory=list)
    traj_has_pi: list[bool] = field(default_factory=list)
    traj_pi: list[np.ndarray] = field(default_factory=list)
    traj_root_q: list[np.ndarray] = field(default_factory=list)


def extract_future_world_model_targets(
    region_obs_seq: np.ndarray,
    global_obs_seq: np.ndarray,
    player_count: int,
    future_offset: int = 35,
    terminal_region_obs: Optional[np.ndarray] = None,
    terminal_global_obs: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract self-supervised ~1-round-ahead targets from a completed episode trajectory
    using exact ai-training/stateEncoder.ts v2 feature indices:
      - region controller one-hot slice: region_obs[:, 6 + P : 6 + 2*P + 1] (0=uncontrolled, 1..P=house)
      - house stats offset: 47 + 3*P + h*16 + [0, 1, 3] for [vp/7, land/15, pt/20].
    """
    l_steps = int(region_obs_seq.shape[0])
    p = int(player_count)
    ctrl_start = 6 + p
    ctrl_end = 6 + 2 * p + 1
    house_stats_off = 47 + 3 * p
    house_stats_dim = 16

    if region_obs_seq.shape[-1] < ctrl_end:
        raise ValueError(
            f"region_obs feat dim {region_obs_seq.shape[-1]} < required {ctrl_end} for {p}P"
        )
    if global_obs_seq.shape[-1] < house_stats_off + p * house_stats_dim:
        raise ValueError(
            f"global_obs feat dim {global_obs_seq.shape[-1]} < required "
            f"{house_stats_off + p * house_stats_dim} for {p}P"
        )

    use_terminal = (
        terminal_region_obs is not None
        and terminal_global_obs is not None
        and bool((terminal_region_obs[:, ctrl_start:ctrl_end].sum(axis=1) > 0.5).all())
    )
    if use_terminal:
        assert terminal_region_obs is not None and terminal_global_obs is not None
        lookup_reg = np.concatenate([region_obs_seq, terminal_region_obs[None, ...]], axis=0)
        lookup_glob = np.concatenate([global_obs_seq, terminal_global_obs[None, ...]], axis=0)
        max_t = l_steps
    else:
        lookup_reg = region_obs_seq
        lookup_glob = global_obs_seq
        max_t = max(0, l_steps - 1)

    fut_idx = np.minimum(max_t, np.arange(l_steps, dtype=np.int64) + max(0, int(future_offset)))
    fut_ctrl_onehot = lookup_reg[fut_idx, :, ctrl_start:ctrl_end]
    future_region_ctrl = np.argmax(fut_ctrl_onehot, axis=-1).astype(np.int64, copy=False)

    house_bases = house_stats_off + np.arange(p, dtype=np.int64) * house_stats_dim
    econ_cols = house_bases[:, None] + np.array([0, 1, 3], dtype=np.int64)[None, :]
    fut_glob = lookup_glob[fut_idx]
    future_house_econ = np.ascontiguousarray(fut_glob[:, econ_cols], dtype=_FLOAT32_LE)
    return future_region_ctrl, future_house_econ


def extract_opponent_order_intent_targets(
    region_obs_seq: np.ndarray,
    global_obs_seq: np.ndarray,
    player_count: int,
) -> np.ndarray:
    """
    Extract zero-leakage self-supervised Opponent Order Intent targets [L, R] (int64, -100 ignore)
    from a completed episode trajectory using exact ai-training/stateEncoder.ts feature offsets:
      - global_obs[:, 0]         : round / 10
      - global_obs[:, 3:3+P]     : acting house one-hot
      - global_obs[:, 3+P]       : MicroPhase.PLACE_ORDER (1.0 during Planning Phase)
      - region_obs[:, :, 6+P:7+2P]    : controller one-hot (0=none, 1..P=house)
      - region_obs[:, :, 18+2P:23+2P] : visible order family [March, Defense, Support, CP, Raid]

    At each Planning Phase step t, every enemy-controlled region r that reveals an order at the
    first post-Planning step t_rev in the same round receives its true 5-way order family (0..4).
    """
    l_steps = int(region_obs_seq.shape[0])
    num_regions = int(region_obs_seq.shape[1])
    p = int(player_count)
    ctrl_start = 6 + p
    ctrl_end = 6 + 2 * p + 1
    order_fam_start = 18 + 2 * p
    order_fam_end = order_fam_start + 5

    targets = np.full((l_steps, num_regions), -100, dtype=np.int64)
    if l_steps == 0 or region_obs_seq.shape[-1] < order_fam_end or global_obs_seq.shape[-1] < 4 + p:
        return targets

    rounds = global_obs_seq[:, 0]
    acting = np.argmax(global_obs_seq[:, 3 : 3 + p], axis=-1)
    is_po = global_obs_seq[:, 3 + p] > 0.5
    ctrl = np.argmax(region_obs_seq[:, :, ctrl_start:ctrl_end], axis=-1)  # [L, R] in 0..P
    order_fams = region_obs_seq[:, :, order_fam_start:order_fam_end]  # [L, R, 5]
    has_vis_order = order_fams.sum(axis=-1) > 0.5  # [L, R]
    vis_order_cls = np.argmax(order_fams, axis=-1).astype(np.int64, copy=False)  # [L, R]

    next_reveal_t = -1
    next_reveal_round = -1.0
    for t in range(l_steps - 1, -1, -1):
        r_val = float(rounds[t])
        if not bool(is_po[t]):
            next_reveal_t = t
            next_reveal_round = r_val
        elif next_reveal_t >= 0 and abs(next_reveal_round - r_val) < 0.02:
            enemy_mask = (ctrl[t] > 0) & (ctrl[t] != (int(acting[t]) + 1))
            valid = enemy_mask & has_vis_order[next_reveal_t]
            if valid.any():
                targets[t, valid] = vis_order_cls[next_reveal_t, valid]

    return targets


def _make_timeline_entry(
    state_meta: dict[str, Any],
    house_ids: list[str],
    values: Sequence[float],
) -> dict[str, Any]:
    cp = int(state_meta["currentPlayer"])
    acting_house = house_ids[cp] if 0 <= cp < len(house_ids) else house_ids[0]
    log_count = int(state_meta.get("logCount", 0))
    return {
        "logIndex": max(0, log_count - 1),
        "round": int(state_meta["rounds"]),
        "step": int(state_meta["episodeSteps"]),
        "actingHouse": acting_house,
        "values": {house_ids[k]: float(values[k]) for k in range(len(house_ids))},
    }


def _resolve_root_q_vector(
    root_q: Any,
    acting_seat: int,
    player_count: int,
    fallback_critic: Optional[list[float]],
) -> list[float]:
    if isinstance(root_q, (list, tuple)) and len(root_q) == player_count:
        return [float(x) for x in root_q]
    if isinstance(root_q, np.ndarray) and root_q.size == player_count:
        return [float(x) for x in root_q.reshape(-1).tolist()]
    base = list(fallback_critic) if fallback_critic is not None else [0.0] * player_count
    if isinstance(root_q, (int, float)) and 0 <= acting_seat < player_count:
        base[acting_seat] = float(root_q)
    return base


def _reader_thread_main(
    slot: _WorkerSlot,
    frame_queue: queue.Queue[tuple[str, int, Any, bytes]],
) -> None:
    try:
        while True:
            meta, payload = slot.client.recv_frame()
            frame_queue.put(("frame", slot.worker_id, meta, payload))
    except EOFError:
        if slot.client.is_closing:
            frame_queue.put(("eof", slot.worker_id, None, b""))
        else:
            err = slot.client.build_crash_error(EOFError("Unexpected EOF from mctsWorker stdout"))
            frame_queue.put(("error", slot.worker_id, err, b""))
    except Exception as exc:
        if slot.client.is_closing:
            frame_queue.put(("eof", slot.worker_id, None, b""))
        else:
            frame_queue.put(("error", slot.worker_id, exc, b""))


def run_parallel_mcts_games(
    game_specs: Sequence[MctsGameSpec],
    primary_evaluator: BatchedGpuEvaluator,
    search_cfg: MctsSearchConfig,
    num_workers: int = 8,
    encoder_version: int = 2,
    opponent_evaluator: Optional[BatchedGpuEvaluator] = None,
    search_phases: Optional[Sequence[int]] = DEFAULT_MCTS_SEARCH_PHASES,
    opponent_deterministic: bool = False,
    fast_phase_deterministic: bool = True,
    collect_exports: bool = False,
    record_timeline: bool = False,
    on_mcts_sample: Optional[Callable[[MctsSample], None]] = None,
    on_game_complete: Optional[Callable[[dict[str, Any]], None]] = None,
    coalesce_timeout_ms: float = 1.0,
    max_steps_per_game: int = 5000,
    base_seed: int = 2026,
    server_dir: Path = _SERVER_DIR,
    worker_factory: Optional[Callable[[int, int], MctsWorkerClient]] = None,
    full_search_prob: float = 1.0,
    early_temp: Optional[float] = None,
    late_temp: Optional[float] = None,
    early_temp_rounds: int = 3,
    collect_trajectories: bool = False,
    future_offset: int = 35,
) -> dict[str, Any]:
    """
    Coordinate parallel mctsWorker.ts subprocesses using one main-thread dynamic-batching
    GPU inference server.

    Each worker runs its own reader thread pushing frames to a shared Queue, while the main
    thread drains ready `eval_req` batches (with up to `coalesce_timeout_ms` bounded
    coalescing when other searches are in flight), executes one combined PyTorch BF16
    forward pass, and replies to every waiting worker without deadlock.
    """
    specs = list(game_specs)
    if not specs:
        raise ValueError("game_specs must be non-empty")

    p = primary_evaluator.player_count
    for spec in specs:
        if len(spec.seat_controllers) != p:
            raise ValueError(
                f"Game {spec.game_index}: expected {p} seat_controllers, got {len(spec.seat_controllers)}"
            )
        for ctrl in spec.seat_controllers:
            if ctrl not in VALID_CONTROLLERS:
                raise ValueError(f"Unknown seat controller {ctrl!r}")
            if ctrl == "checkpoint" and opponent_evaluator is None:
                raise ValueError(
                    f"Game {spec.game_index} uses 'checkpoint' controller but opponent_evaluator is None"
                )

    effective_workers = max(1, min(int(num_workers), len(specs)))
    phase_set: Optional[frozenset[int]] = (
        frozenset(int(ph) for ph in search_phases) if search_phases is not None else None
    )
    coalesce_sec = max(0.0, float(coalesce_timeout_ms) / 1000.0)
    rng = np.random.default_rng(int(base_seed))

    slots: list[_WorkerSlot] = []
    frame_queue: queue.Queue[tuple[str, int, Any, bytes]] = queue.Queue()
    t_start = time.perf_counter()

    try:
        for wid in range(effective_workers):
            worker_seed = int(base_seed) + wid * 101
            if worker_factory is not None:
                client = worker_factory(wid, worker_seed)
            else:
                client = MctsWorkerClient(
                    player_count=p,
                    encoder_version=encoder_version,
                    seed=worker_seed,
                    server_dir=server_dir,
                    worker_id=wid,
                )
            validate_model_against_worker(primary_evaluator.model, client, "Primary model")
            if opponent_evaluator is not None:
                validate_model_against_worker(opponent_evaluator.model, client, "Opponent model")
            slot = _WorkerSlot(worker_id=wid, client=client)
            t = threading.Thread(
                target=_reader_thread_main,
                args=(slot, frame_queue),
                name=f"agot-mcts-reader-{wid}",
                daemon=True,
            )
            slot.reader_thread = t
            slots.append(slot)
            t.start()

        house_ids = list(slots[0].client.house_ids)
        adjacency = slots[0].client.adjacency

        next_game_idx = 0

        def _assign_next_game(slot: _WorkerSlot) -> bool:
            nonlocal next_game_idx
            if next_game_idx >= len(specs):
                slot.active = False
                slot.state = "idle"
                slot.game_spec = None
                return False
            spec = specs[next_game_idx]
            next_game_idx += 1
            slot.active = True
            slot.state = "wait_state"
            slot.game_spec = spec
            slot.last_state_meta = None
            slot.last_reg = None
            slot.last_glob = None
            slot.last_mask = None
            slot.last_root_critic_values = None
            slot.steps_in_game = 0
            slot.searches_in_game = 0
            slot.search_depth_sum = 0.0
            slot.search_sims_sum = 0
            slot.search_ms_sum = 0.0
            slot.timeline = []
            slot.last_timeline_log_count = -1
            slot.last_timeline_step = -1
            slot.pending_game_result = None
            slot.traj_reg = []
            slot.traj_glob = []
            slot.traj_mask = []
            slot.traj_cp = []
            slot.traj_has_pi = []
            slot.traj_pi = []
            slot.traj_root_q = []
            slot.client.send_reset(spec.seed, spec.seat_names)
            return True

        for slot in slots:
            _assign_next_game(slot)

        completed_results: list[dict[str, Any]] = []
        total_searches = 0
        total_sims = 0
        total_depth_sum = 0.0
        total_eval_batches = 0
        total_eval_leaves = 0

        def _finalize_game(slot: _WorkerSlot, result: dict[str, Any]) -> None:
            completed_results.append(result)
            if on_game_complete is not None:
                on_game_complete(result)
            _assign_next_game(slot)

        while len(completed_results) < len(specs):
            first = frame_queue.get()
            items: list[tuple[str, int, Any, bytes]] = [first]
            while True:
                try:
                    items.append(frame_queue.get_nowait())
                except queue.Empty:
                    break

            # Bounded coalescing: if at least one eval_req arrived while other workers are
            # still inside search_start, wait at most coalesce_sec so they batch together.
            if coalesce_sec > 0.0:
                eval_req_wids = {
                    wid
                    for typ, wid, meta, _ in items
                    if typ == "frame" and meta.get("type") == "eval_req"
                }
                if eval_req_wids:
                    finished_search_wids = {
                        wid
                        for typ, wid, meta, _ in items
                        if (typ == "frame" and meta.get("type") == "search_done")
                        or typ in ("error", "eof")
                    }
                    searching_wids = {
                        s.worker_id
                        for s in slots
                        if s.active and s.state == "searching" and s.worker_id not in finished_search_wids
                    }
                    if not searching_wids.issubset(eval_req_wids):
                        deadline = time.perf_counter() + coalesce_sec
                        while not searching_wids.issubset(eval_req_wids):
                            rem = deadline - time.perf_counter()
                            if rem <= 0.0:
                                break
                            try:
                                nxt = frame_queue.get(timeout=rem)
                            except queue.Empty:
                                break
                            new_items = [nxt]
                            while True:
                                try:
                                    new_items.append(frame_queue.get_nowait())
                                except queue.Empty:
                                    break
                            items.extend(new_items)
                            saw_error = False
                            for typ, wid, meta, _ in new_items:
                                if typ == "error":
                                    saw_error = True
                                    searching_wids.discard(wid)
                                elif typ == "eof":
                                    searching_wids.discard(wid)
                                elif typ == "frame" and meta.get("type") == "eval_req":
                                    eval_req_wids.add(wid)
                                elif typ == "frame" and meta.get("type") == "search_done":
                                    searching_wids.discard(wid)
                            if saw_error:
                                break

            eval_reqs: list[tuple[_WorkerSlot, dict[str, Any], bytes]] = []
            search_dones: list[tuple[_WorkerSlot, dict[str, Any], bytes]] = []
            states: list[tuple[_WorkerSlot, dict[str, Any], bytes]] = []
            exports: list[tuple[_WorkerSlot, dict[str, Any]]] = []

            for typ, wid, meta, payload in items:
                if typ == "error":
                    raise meta
                if typ == "eof":
                    slot = slots[wid]
                    if slot.active:
                        raise RuntimeError(
                            f"MctsWorker {wid} exited unexpectedly while active (state={slot.state})"
                        )
                    continue
                slot = slots[wid]
                mtype = meta.get("type")
                if mtype == "eval_req":
                    eval_reqs.append((slot, meta, payload))
                elif mtype == "search_done":
                    search_dones.append((slot, meta, payload))
                elif mtype == "state":
                    states.append((slot, meta, payload))
                elif mtype == "export":
                    exports.append((slot, meta))
                else:
                    raise RuntimeError(f"Unexpected frame type from worker {wid}: {mtype!r}")

            # 1. Handle completed game exports
            for slot, export_meta in exports:
                result = slot.pending_game_result
                if result is None:
                    raise RuntimeError(f"Worker {slot.worker_id} received export with no pending game")
                result["export"] = export_meta
                if record_timeline:
                    result["value_timeline"] = list(slot.timeline)
                slot.pending_game_result = None
                _finalize_game(slot, result)

            # 2. Handle finished MCTS searches -> optional timeline/sample hooks -> step(bestAction)
            for slot, sd_meta, payload in search_dones:
                spec = slot.game_spec
                last_meta = slot.last_state_meta
                if spec is None or last_meta is None:
                    raise RuntimeError(f"Worker {slot.worker_id} received search_done without active state")

                pi_mcts = slot.client.decode_search_done_payload(payload)
                best_action = int(sd_meta["bestAction"])
                sims_done = int(sd_meta.get("totalSims", search_cfg.sims))
                avg_depth = float(sd_meta.get("avgDepth", 0.0))
                search_ms = float(sd_meta.get("elapsedMs", 0.0))

                slot.searches_in_game += 1
                slot.search_sims_sum += sims_done
                slot.search_depth_sum += avg_depth
                slot.search_ms_sum += search_ms
                total_searches += 1
                total_sims += sims_done
                total_depth_sum += avg_depth

                cp = int(last_meta["currentPlayer"])
                root_q_vec = _resolve_root_q_vector(
                    sd_meta.get("rootQ"), cp, p, slot.last_root_critic_values
                )

                if on_mcts_sample is not None and slot.last_reg is not None and slot.last_glob is not None and slot.last_mask is not None:
                    on_mcts_sample(
                        MctsSample(
                            game_index=spec.game_index,
                            round=int(last_meta["rounds"]),
                            step=int(last_meta["episodeSteps"]),
                            current_player=cp,
                            micro_phase=int(last_meta["microPhase"]),
                            region_obs=slot.last_reg,
                            global_obs=slot.last_glob,
                            action_mask=slot.last_mask,
                            pi_mcts=pi_mcts,
                            root_q=np.asarray(root_q_vec, dtype=_FLOAT32_LE),
                            best_action=best_action,
                        )
                    )

                if record_timeline:
                    ep_step = int(last_meta["episodeSteps"])
                    log_count = int(last_meta.get("logCount", 0))
                    if ep_step != slot.last_timeline_step:
                        slot.timeline.append(_make_timeline_entry(last_meta, house_ids, root_q_vec))
                        slot.last_timeline_log_count = log_count
                        slot.last_timeline_step = ep_step

                if collect_trajectories and slot.last_reg is not None and slot.last_glob is not None and slot.last_mask is not None:
                    slot.traj_reg.append(slot.last_reg)
                    slot.traj_glob.append(slot.last_glob)
                    slot.traj_mask.append(slot.last_mask)
                    slot.traj_cp.append(cp)
                    slot.traj_has_pi.append(True)
                    slot.traj_pi.append(pi_mcts)
                    slot.traj_root_q.append(np.asarray(root_q_vec, dtype=_FLOAT32_LE))

                slot.last_root_critic_values = None
                slot.steps_in_game += 1
                if slot.steps_in_game > max_steps_per_game:
                    raise RuntimeError(
                        f"Game {spec.game_index} exceeded max_steps_per_game={max_steps_per_game}"
                    )
                slot.state = "wait_state"
                slot.client.send_step(best_action)

            # 3. Dynamic-batched GPU evaluation for all queued eval_req frames
            if eval_reqs:
                decoded_reqs: list[tuple[_WorkerSlot, int, np.ndarray, np.ndarray, np.ndarray]] = []
                non_empty_regs: list[np.ndarray] = []
                non_empty_globs: list[np.ndarray] = []
                non_empty_masks: list[np.ndarray] = []
                for slot, er_meta, payload in eval_reqs:
                    k = int(er_meta["batchSize"])
                    reg_k, glob_k, mask_k = slot.client.decode_eval_req_payload(payload, k)
                    decoded_reqs.append((slot, k, reg_k, glob_k, mask_k))
                    if k > 0:
                        non_empty_regs.append(reg_k)
                        non_empty_globs.append(glob_k)
                        non_empty_masks.append(mask_k)

                if non_empty_regs:
                    big_reg = np.concatenate(non_empty_regs, axis=0)
                    big_glob = np.concatenate(non_empty_globs, axis=0)
                    big_mask = np.concatenate(non_empty_masks, axis=0)
                    priors_all, values_all = primary_evaluator.evaluate(big_reg, big_glob, big_mask)
                    total_eval_batches += 1
                    total_eval_leaves += int(big_reg.shape[0])
                else:
                    priors_all = np.empty((0, primary_evaluator.action_dim), dtype=_FLOAT32_LE)
                    values_all = np.empty((0, p), dtype=_FLOAT32_LE)

                offset = 0
                for slot, k, _, _, _ in decoded_reqs:
                    if k == 0:
                        slot.client.send_eval_res(
                            np.empty((0, primary_evaluator.action_dim), dtype=_FLOAT32_LE),
                            np.empty((0, p), dtype=_FLOAT32_LE),
                        )
                    else:
                        p_slice = priors_all[offset : offset + k]
                        v_slice = values_all[offset : offset + k]
                        offset += k
                        if slot.last_root_critic_values is None:
                            slot.last_root_critic_values = [float(x) for x in v_slice[0].tolist()]
                        slot.client.send_eval_res(p_slice, v_slice)

            # 4. Handle incoming state frames (terminal, MCTS search_start, or fast/opponent step)
            primary_act_pending: list[tuple[_WorkerSlot, np.ndarray, np.ndarray, np.ndarray, bool, float, bool]] = []
            opponent_act_pending: list[tuple[_WorkerSlot, np.ndarray, np.ndarray, np.ndarray]] = []
            macro_pending: list[tuple[_WorkerSlot, int, np.ndarray, np.ndarray, np.ndarray]] = []
            heuristic_pending: list[tuple[_WorkerSlot, int, np.ndarray, np.ndarray, np.ndarray]] = []
            critic_only_pending: list[tuple[_WorkerSlot, dict[str, Any], np.ndarray, np.ndarray, np.ndarray, bool]] = []

            def _record_non_search_step(
                slot: _WorkerSlot,
                reg_s: np.ndarray,
                glob_s: np.ndarray,
                mask_s: np.ndarray,
                cp_s: int,
            ) -> None:
                if collect_trajectories:
                    slot.traj_reg.append(reg_s)
                    slot.traj_glob.append(glob_s)
                    slot.traj_mask.append(mask_s)
                    slot.traj_cp.append(cp_s)
                    slot.traj_has_pi.append(False)
                    slot.traj_pi.append(
                        np.zeros((primary_evaluator.action_dim,), dtype=_FLOAT32_LE)
                    )
                    slot.traj_root_q.append(np.zeros((p,), dtype=_FLOAT32_LE))

            for slot, st_meta, payload in states:
                spec = slot.game_spec
                if spec is None:
                    raise RuntimeError(f"Worker {slot.worker_id} received state with no assigned game")

                reg, glob, mask = slot.client.decode_state_payload(payload)
                slot.last_state_meta = st_meta
                slot.last_reg = reg
                slot.last_glob = glob
                slot.last_mask = mask

                done = bool(st_meta["done"])
                cp = int(st_meta["currentPlayer"])
                micro_phase = int(st_meta["microPhase"])
                legal_count = int(st_meta.get("legalCount", int(mask.sum())))
                log_count = int(st_meta.get("logCount", 0))
                ep_step = int(st_meta["episodeSteps"])

                if done:
                    term_rewards = [float(x) for x in st_meta.get("terminalRewards", [0.0] * p)]
                    game_summary: dict[str, Any] = {
                        "game_index": int(spec.game_index),
                        "seed": int(spec.seed),
                        "house_ids": house_ids,
                        "seat_controllers": list(spec.seat_controllers),
                        "winner": int(st_meta["winner"]),
                        "rounds": int(st_meta["rounds"]),
                        "episode_steps": ep_step,
                        "log_count": log_count,
                        "terminal_rewards": term_rewards,
                        "searches": int(slot.searches_in_game),
                        "total_sims": int(slot.search_sims_sum),
                        "avg_depth": (
                            slot.search_depth_sum / slot.searches_in_game
                            if slot.searches_in_game > 0
                            else 0.0
                        ),
                        "search_ms": float(slot.search_ms_sum),
                        "metadata": spec.metadata or {},
                    }
                    if collect_trajectories and slot.traj_reg:
                        reg_seq = np.stack(slot.traj_reg, axis=0).astype(_FLOAT32_LE, copy=False)
                        glob_seq = np.stack(slot.traj_glob, axis=0).astype(_FLOAT32_LE, copy=False)
                        mask_seq = np.stack(slot.traj_mask, axis=0).astype(np.uint8, copy=False)
                        cp_seq = np.asarray(slot.traj_cp, dtype=np.int64)
                        has_pi_seq = np.asarray(slot.traj_has_pi, dtype=bool)
                        pi_seq = np.stack(slot.traj_pi, axis=0).astype(_FLOAT32_LE, copy=False)
                        root_q_seq = np.stack(slot.traj_root_q, axis=0).astype(_FLOAT32_LE, copy=False)
                        fut_ctrl, fut_econ = extract_future_world_model_targets(
                            reg_seq,
                            glob_seq,
                            player_count=p,
                            future_offset=future_offset,
                            terminal_region_obs=reg,
                            terminal_global_obs=glob,
                        )
                        opp_ord_target = extract_opponent_order_intent_targets(
                            reg_seq,
                            glob_seq,
                            player_count=p,
                        )
                        game_summary["trajectory"] = {
                            "region_obs": reg_seq,
                            "global_obs": glob_seq,
                            "action_mask": mask_seq,
                            "current_player": cp_seq,
                            "has_policy_target": has_pi_seq,
                            "pi_target": pi_seq,
                            "root_q": root_q_seq,
                            "future_region_ctrl": fut_ctrl,
                            "future_house_econ": fut_econ,
                            "opp_order_target": opp_ord_target,
                            "terminal_rewards": np.asarray(term_rewards, dtype=_FLOAT32_LE),
                        }
                    if record_timeline:
                        if ep_step != slot.last_timeline_step:
                            slot.pending_game_result = game_summary
                            critic_only_pending.append((slot, st_meta, reg, glob, mask, True))
                            continue
                        if not collect_exports:
                            game_summary["value_timeline"] = list(slot.timeline)
                    if collect_exports:
                        slot.pending_game_result = game_summary
                        slot.state = "wait_export"
                        slot.client.send_export()
                    else:
                        _finalize_game(slot, game_summary)
                    continue

                if slot.steps_in_game >= max_steps_per_game:
                    raise RuntimeError(
                        f"Game {spec.game_index} exceeded max_steps_per_game={max_steps_per_game} "
                        f"at round={st_meta['rounds']}"
                    )

                if not (0 <= cp < p):
                    raise RuntimeError(
                        f"Non-terminal state on game {spec.game_index} has invalid currentPlayer={cp}"
                    )

                ctrl = spec.seat_controllers[cp]
                cur_round = int(st_meta["rounds"])
                has_temp_schedule = early_temp is not None or late_temp is not None
                if has_temp_schedule:
                    sched_temp = float(
                        early_temp
                        if cur_round <= early_temp_rounds and early_temp is not None
                        else (late_temp if late_temp is not None else search_cfg.temperature)
                    )
                else:
                    sched_temp = float(search_cfg.temperature)

                eligible_search = (
                    ctrl == "mcts"
                    and legal_count > 1
                    and (phase_set is None or micro_phase in phase_set)
                )
                will_search = bool(
                    eligible_search
                    and (full_search_prob >= 1.0 or rng.random() < full_search_prob)
                )
                need_critic = bool(
                    record_timeline
                    and not will_search
                    and (ep_step == 0 or log_count != slot.last_timeline_log_count)
                    and ep_step != slot.last_timeline_step
                )

                if will_search:
                    slot.state = "searching"
                    slot.last_root_critic_values = None
                    step_cfg = (
                        replace(search_cfg, temperature=sched_temp)
                        if has_temp_schedule
                        else search_cfg
                    )
                    slot.client.start_search(step_cfg)
                    continue

                if ctrl == "mcts":
                    if legal_count <= 1:
                        only_act = int(np.argmax(mask))
                        _record_non_search_step(slot, reg, glob, mask, cp)
                        if need_critic:
                            critic_only_pending.append((slot, st_meta, reg, glob, mask, False))
                        slot.steps_in_game += 1
                        slot.state = "wait_state"
                        slot.client.send_step(only_act)
                    else:
                        if has_temp_schedule:
                            act_det = sched_temp <= 1e-6
                            act_temp = max(sched_temp, 1e-6)
                        else:
                            act_det = bool(fast_phase_deterministic)
                            act_temp = 1.0
                        primary_act_pending.append(
                            (slot, reg, glob, mask, act_det, act_temp, need_critic)
                        )
                elif ctrl == "raw_self":
                    if legal_count <= 1 and not need_critic:
                        _record_non_search_step(slot, reg, glob, mask, cp)
                        slot.steps_in_game += 1
                        slot.state = "wait_state"
                        slot.client.send_step(int(np.argmax(mask)))
                    else:
                        primary_act_pending.append(
                            (slot, reg, glob, mask, opponent_deterministic, 1.0, need_critic)
                        )
                elif ctrl == "checkpoint":
                    if need_critic:
                        critic_only_pending.append((slot, st_meta, reg, glob, mask, False))
                    if legal_count <= 1:
                        _record_non_search_step(slot, reg, glob, mask, cp)
                        slot.steps_in_game += 1
                        slot.state = "wait_state"
                        slot.client.send_step(int(np.argmax(mask)))
                    else:
                        opponent_act_pending.append((slot, reg, glob, mask))
                elif ctrl == "macro_defense":
                    if need_critic:
                        critic_only_pending.append((slot, st_meta, reg, glob, mask, False))
                    macro_pending.append((slot, cp, reg, glob, mask))
                elif ctrl == "heuristic":
                    if need_critic:
                        critic_only_pending.append((slot, st_meta, reg, glob, mask, False))
                    heuristic_pending.append((slot, cp, reg, glob, mask))
                elif ctrl == "random":
                    if need_critic:
                        critic_only_pending.append((slot, st_meta, reg, glob, mask, False))
                    _record_non_search_step(slot, reg, glob, mask, cp)
                    act = int(sample_uniform_legal_actions(mask[None, ...], rng)[0])
                    slot.steps_in_game += 1
                    slot.state = "wait_state"
                    slot.client.send_step(act)

            # Batched Critic-only timeline evaluations (including terminal states)
            if critic_only_pending:
                c_reg = np.stack([x[2] for x in critic_only_pending], axis=0)
                c_glob = np.stack([x[3] for x in critic_only_pending], axis=0)
                c_mask = np.stack([x[4] for x in critic_only_pending], axis=0)
                _, c_vals = primary_evaluator.evaluate(c_reg, c_glob, c_mask)
                for idx, (slot, st_meta, _, _, _, is_done_export) in enumerate(critic_only_pending):
                    slot.timeline.append(
                        _make_timeline_entry(st_meta, house_ids, c_vals[idx].tolist())
                    )
                    slot.last_timeline_log_count = int(st_meta.get("logCount", 0))
                    slot.last_timeline_step = int(st_meta["episodeSteps"])
                    if is_done_export:
                        game_summary = slot.pending_game_result
                        assert game_summary is not None
                        if collect_exports:
                            slot.state = "wait_export"
                            slot.client.send_export()
                        else:
                            game_summary["value_timeline"] = list(slot.timeline)
                            slot.pending_game_result = None
                            _finalize_game(slot, game_summary)

            # Batched raw_self / fast-phase actions (reusing critic values for timeline)
            if primary_act_pending:
                grouped: dict[tuple[bool, float], list[tuple[_WorkerSlot, np.ndarray, np.ndarray, np.ndarray, bool, float, bool]]] = {}
                for item in primary_act_pending:
                    grouped.setdefault((item[4], float(item[5])), []).append(item)

                for (det_flag, temp_val), sub in grouped.items():
                    p_reg = np.stack([x[1] for x in sub], axis=0)
                    p_glob = np.stack([x[2] for x in sub], axis=0)
                    p_mask = np.stack([x[3] for x in sub], axis=0)
                    acts, vals = primary_evaluator.act(
                        p_reg,
                        p_glob,
                        p_mask,
                        deterministic=det_flag,
                        temperature=temp_val,
                        rng=rng,
                    )
                    for idx, (slot, reg_i, glob_i, mask_i, _, _, need_critic) in enumerate(sub):
                        if slot.last_state_meta is not None:
                            _record_non_search_step(
                                slot,
                                reg_i,
                                glob_i,
                                mask_i,
                                int(slot.last_state_meta["currentPlayer"]),
                            )
                        if need_critic and slot.last_state_meta is not None:
                            slot.timeline.append(
                                _make_timeline_entry(
                                    slot.last_state_meta, house_ids, vals[idx].tolist()
                                )
                            )
                            slot.last_timeline_log_count = int(
                                slot.last_state_meta.get("logCount", 0)
                            )
                            slot.last_timeline_step = int(slot.last_state_meta["episodeSteps"])
                        slot.steps_in_game += 1
                        slot.state = "wait_state"
                        slot.client.send_step(int(acts[idx]))

            # Batched opponent checkpoint actions
            if opponent_act_pending:
                assert opponent_evaluator is not None
                o_reg = np.stack([x[1] for x in opponent_act_pending], axis=0)
                o_glob = np.stack([x[2] for x in opponent_act_pending], axis=0)
                o_mask = np.stack([x[3] for x in opponent_act_pending], axis=0)
                acts, _ = opponent_evaluator.act(
                    o_reg, o_glob, o_mask, deterministic=opponent_deterministic, rng=rng
                )
                for idx, (slot, reg_i, glob_i, mask_i) in enumerate(opponent_act_pending):
                    if slot.last_state_meta is not None:
                        _record_non_search_step(
                            slot,
                            reg_i,
                            glob_i,
                            mask_i,
                            int(slot.last_state_meta["currentPlayer"]),
                        )
                    slot.steps_in_game += 1
                    slot.state = "wait_state"
                    slot.client.send_step(int(acts[idx]))

            # Batched MacroDefenseBot actions
            if macro_pending:
                m_cp = np.array([x[1] for x in macro_pending], dtype=np.int64)
                m_reg = np.stack([x[2] for x in macro_pending], axis=0)
                m_glob = np.stack([x[3] for x in macro_pending], axis=0)
                m_mask = np.stack([x[4] for x in macro_pending], axis=0)
                acts = select_macro_defense_actions(
                    region_obs=m_reg,
                    global_obs=m_glob,
                    action_mask=m_mask,
                    current_player=m_cp,
                    player_count=p,
                    rng=rng,
                    adjacency=adjacency,
                )
                for idx, (slot, cp_i, reg_i, glob_i, mask_i) in enumerate(macro_pending):
                    _record_non_search_step(slot, reg_i, glob_i, mask_i, cp_i)
                    slot.steps_in_game += 1
                    slot.state = "wait_state"
                    slot.client.send_step(int(acts[idx]))

            # Batched HeuristicBot actions
            if heuristic_pending:
                h_cp = np.array([x[1] for x in heuristic_pending], dtype=np.int64)
                h_reg = np.stack([x[2] for x in heuristic_pending], axis=0)
                h_glob = np.stack([x[3] for x in heuristic_pending], axis=0)
                h_mask = np.stack([x[4] for x in heuristic_pending], axis=0)
                acts = select_heuristic_actions(
                    region_obs=h_reg,
                    global_obs=h_glob,
                    action_mask=h_mask,
                    current_player=h_cp,
                    player_count=p,
                    rng=rng,
                    adjacency=adjacency,
                )
                for idx, (slot, cp_i, reg_i, glob_i, mask_i) in enumerate(heuristic_pending):
                    _record_non_search_step(slot, reg_i, glob_i, mask_i, cp_i)
                    slot.steps_in_game += 1
                    slot.state = "wait_state"
                    slot.client.send_step(int(acts[idx]))

        elapsed_sec = time.perf_counter() - t_start
        completed_results.sort(key=lambda r: int(r["game_index"]))
        avg_search_depth = total_depth_sum / total_searches if total_searches > 0 else 0.0
        searches_per_sec = total_searches / elapsed_sec if elapsed_sec > 0 else 0.0
        avg_eval_batch = total_eval_leaves / total_eval_batches if total_eval_batches > 0 else 0.0

        return {
            "games": completed_results,
            "house_ids": house_ids,
            "player_count": p,
            "elapsed_sec": float(elapsed_sec),
            "total_searches": int(total_searches),
            "total_sims": int(total_sims),
            "avg_search_depth": float(avg_search_depth),
            "searches_per_sec": float(searches_per_sec),
            "total_eval_batches": int(total_eval_batches),
            "total_eval_leaves": int(total_eval_leaves),
            "avg_eval_batch": float(avg_eval_batch),
        }
    finally:
        for slot in slots:
            slot.active = False
            slot.client.is_closing = True
        for slot in slots:
            try:
                slot.client.close()
            except Exception:
                pass
        for slot in slots:
            if slot.reader_thread is not None and slot.reader_thread.is_alive():
                slot.reader_thread.join(timeout=1.0)


def generate_alphazero_selfplay_episodes(
    primary_evaluator: BatchedGpuEvaluator,
    search_cfg: MctsSearchConfig,
    num_games: int,
    num_workers: int = 14,
    encoder_version: int = 2,
    full_search_prob: float = 0.25,
    early_temp: float = 0.45,
    late_temp: float = 0.15,
    early_temp_rounds: int = 3,
    future_offset: int = 35,
    search_phases: Optional[Sequence[int]] = DEFAULT_MCTS_SEARCH_PHASES,
    base_seed: int = 2026,
    coalesce_timeout_ms: float = 1.0,
    max_steps_per_game: int = 5000,
    server_dir: Path = _SERVER_DIR,
    worker_factory: Optional[Callable[[int, int], MctsWorkerClient]] = None,
    on_game_complete: Optional[Callable[[dict[str, Any]], None]] = None,
    macro_game_frac: float = 0.0,
    pfsp_game_frac: float = 0.0,
    pfsp_evaluator: Optional[BatchedGpuEvaluator] = None,
    opponent_deterministic: bool = False,
) -> dict[str, Any]:
    """
    Generate AlphaZero Expert Iteration episodes with KataGo Playout Cap Randomization,
    optional mixed opponents (MacroDefenseBot / PFSP checkpoints), and self-supervised
    ~1-round-ahead world-model targets.

    In `vs_macro` and `vs_pfsp` games, only the rotated champion seat runs Lookahead/MCTS
    and emits `has_policy_target=True`; opponent steps always get `has_policy_target=False`
    while preserving all game states for Value and World-Model Aux supervision.
    """
    if num_games < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games}")
    if macro_game_frac < 0.0 or macro_game_frac > 1.0:
        raise ValueError(f"macro_game_frac must be in [0, 1], got {macro_game_frac}")
    if pfsp_game_frac < 0.0 or pfsp_game_frac > 1.0:
        raise ValueError(f"pfsp_game_frac must be in [0, 1], got {pfsp_game_frac}")

    n_games = int(num_games)
    n_macro = min(n_games, int(round(n_games * float(macro_game_frac)))) if macro_game_frac > 0.0 else 0
    n_pfsp = (
        min(n_games - n_macro, int(round(n_games * float(pfsp_game_frac))))
        if pfsp_game_frac > 0.0
        else 0
    )
    n_self = n_games - n_macro - n_pfsp

    if n_pfsp > 0 and pfsp_evaluator is None:
        raise ValueError("pfsp_evaluator is required when pfsp_game_frac > 0")

    p = primary_evaluator.player_count
    if n_macro == 0 and n_pfsp == 0:
        game_modes = ["self_play"] * n_games
    else:
        raw_modes = ["self_play"] * n_self + ["vs_macro"] * n_macro + ["vs_pfsp"] * n_pfsp
        perm_rng = np.random.default_rng(int(base_seed) ^ 0xA5A5)
        order = perm_rng.permutation(n_games)
        game_modes = [raw_modes[int(idx)] for idx in order]

    specs: list[MctsGameSpec] = []
    macro_seat_cursor = 0
    pfsp_seat_cursor = 0
    for i, g_mode in enumerate(game_modes):
        if g_mode == "self_play":
            seat_ctrls = ["mcts"] * p
            champ_seat = -1
        elif g_mode == "vs_macro":
            champ_seat = macro_seat_cursor % p
            macro_seat_cursor += 1
            seat_ctrls = ["mcts" if s == champ_seat else "macro_defense" for s in range(p)]
        elif g_mode == "vs_pfsp":
            champ_seat = pfsp_seat_cursor % p
            pfsp_seat_cursor += 1
            seat_ctrls = ["mcts" if s == champ_seat else "checkpoint" for s in range(p)]
        else:
            raise ValueError(f"Unexpected self-play mode: {g_mode!r}")

        specs.append(
            MctsGameSpec(
                game_index=i,
                seed=int(base_seed) + i * 1009,
                seat_controllers=seat_ctrls,
                metadata={"selfplay_mode": g_mode, "champion_seat": champ_seat},
            )
        )

    run_res = run_parallel_mcts_games(
        game_specs=specs,
        primary_evaluator=primary_evaluator,
        search_cfg=search_cfg,
        num_workers=num_workers,
        encoder_version=encoder_version,
        opponent_evaluator=pfsp_evaluator,
        search_phases=search_phases,
        opponent_deterministic=bool(opponent_deterministic),
        collect_exports=False,
        record_timeline=False,
        on_game_complete=on_game_complete,
        coalesce_timeout_ms=coalesce_timeout_ms,
        max_steps_per_game=max_steps_per_game,
        base_seed=base_seed,
        server_dir=server_dir,
        worker_factory=worker_factory,
        full_search_prob=float(full_search_prob),
        early_temp=float(early_temp),
        late_temp=float(late_temp),
        early_temp_rounds=int(early_temp_rounds),
        collect_trajectories=True,
        future_offset=int(future_offset),
    )

    episodes: list[dict[str, Any]] = []
    for g in run_res["games"]:
        traj = g.get("trajectory")
        if traj is None:
            continue
        g_meta = g.get("metadata") or {}
        episodes.append(
            {
                **traj,
                "game_index": int(g["game_index"]),
                "seed": int(g["seed"]),
                "winner": int(g["winner"]),
                "rounds": int(g["rounds"]),
                "episode_steps": int(g["episode_steps"]),
                "searches": int(g["searches"]),
                "avg_depth": float(g["avg_depth"]),
                "selfplay_mode": str(g_meta.get("selfplay_mode", "self_play")),
                "champion_seat": int(g_meta.get("champion_seat", -1)),
            }
        )

    return {
        "episodes": episodes,
        "house_ids": run_res["house_ids"],
        "player_count": p,
        "game_counts": {
            "self_play": n_self,
            "vs_macro": n_macro,
            "vs_pfsp": n_pfsp,
        },
        "elapsed_sec": run_res["elapsed_sec"],
        "total_searches": run_res["total_searches"],
        "total_sims": run_res["total_sims"],
        "avg_search_depth": run_res["avg_search_depth"],
        "searches_per_sec": run_res["searches_per_sec"],
        "total_eval_batches": run_res["total_eval_batches"],
        "avg_eval_batch": run_res["avg_eval_batch"],
    }
