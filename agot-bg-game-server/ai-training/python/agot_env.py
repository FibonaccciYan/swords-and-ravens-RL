from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import struct
import subprocess
import threading
from typing import Any, BinaryIO, Optional, Sequence, Union

import numpy as np

_UINT32_LE = struct.Struct("<I")
_FLOAT32_LE = np.dtype("<f4")
_MAX_JSON_HEADER_BYTES = 64 * 1024 * 1024
_CMD_INFO = b'{"cmd":"info"}\n'
_CMD_RESET = b'{"cmd":"reset"}\n'
_CMD_CLOSE = b'{"cmd":"close"}\n'


@dataclass
class StepBatch:
    """Vectorized observation and transition batch across all environments."""

    region_obs: np.ndarray        # (total_envs, R, F_r) float32
    global_obs: np.ndarray        # (total_envs, F_g) float32
    action_mask: np.ndarray       # (total_envs, A) uint8
    current_player: np.ndarray    # (total_envs,) int64
    dones: np.ndarray             # (total_envs,) bool
    terminal_rewards: np.ndarray  # (total_envs, P) float32
    shaping_rewards: np.ndarray   # (total_envs, P) float32
    winners: np.ndarray           # (total_envs,) int64
    rounds: np.ndarray            # (total_envs,) int64
    episode_steps: np.ndarray     # (total_envs,) int64


def read_exact(stream: BinaryIO, n: int) -> bytes:
    """Read exactly n bytes from a binary stream, handling partial pipe reads safely."""
    if n < 0:
        raise ValueError(f"read_exact expected non-negative byte count, got {n}")
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF while reading from worker stream "
                f"(expected {n} bytes, received {n - remaining})"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


class _WorkerProcess:
    """Manages a single Node.js worker subprocess, binary framing, and stderr draining."""

    def __init__(self, worker_id: int, cmd: list[str], cwd: Path) -> None:
        self.worker_id = worker_id
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=65536,
        )
        if self.proc.stdin is None or self.proc.stdout is None or self.proc.stderr is None:
            raise RuntimeError(f"Worker {worker_id}: failed to attach stdio pipes")

        self.stdin: BinaryIO = self.proc.stdin
        self.stdout: BinaryIO = self.proc.stdout
        self.stderr: BinaryIO = self.proc.stderr

        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"agot-worker-{worker_id}-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        try:
            while True:
                line = self.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(text)
        except Exception:
            # Pipe closed during shutdown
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
            f"Worker {self.worker_id} failed (pid={self.proc.pid}, returncode={rc}): {exc}\n"
            f"--- worker stderr (last {len(self._stderr_lines)} lines) ---\n{stderr_tail}"
        )

    def send(self, data: bytes) -> None:
        try:
            self.stdin.write(data)
            self.stdin.flush()
        except Exception as exc:
            raise self._build_error(exc) from exc

    def read_json_frame(self) -> dict[str, Any]:
        try:
            header = read_exact(self.stdout, 4)
            (json_len,) = _UINT32_LE.unpack(header)
            if json_len == 0 or json_len > _MAX_JSON_HEADER_BYTES:
                raise ValueError(
                    f"Invalid JSON frame length {json_len} (raw header={header!r}); "
                    f"worker stdout may contain unexpected non-protocol output."
                )
            json_bytes = read_exact(self.stdout, json_len)
            return json.loads(json_bytes.decode("utf-8"))
        except Exception as exc:
            raise self._build_error(exc) from exc

    def read_step_frame(self, payload_bytes: int) -> tuple[dict[str, Any], bytes]:
        meta = self.read_json_frame()
        try:
            payload = read_exact(self.stdout, payload_bytes)
            return meta, payload
        except Exception as exc:
            raise self._build_error(exc) from exc

    def close(self) -> None:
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


class AgotVecEnv:
    """
    Parallel multi-process vectorized environment bridging Python RL agents
    to headless Swords & Ravens Node.js workers over binary stdio IPC.
    """

    def __init__(
        self,
        player_count: int = 3,
        num_workers: int = 4,
        envs_per_worker: int = 4,
        seed: int = 42,
        server_dir: Optional[Union[str, Path]] = None,
        encoder_version: int = 1,
    ) -> None:
        if player_count not in (3, 4, 5, 6):
            raise ValueError(f"player_count must be 3, 4, 5, or 6, got {player_count}")
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if envs_per_worker < 1:
            raise ValueError(f"envs_per_worker must be >= 1, got {envs_per_worker}")
        if int(encoder_version) not in (1, 2):
            raise ValueError(f"encoder_version must be 1 or 2, got {encoder_version}")

        node_exe = shutil.which("node")
        if node_exe is None:
            raise FileNotFoundError(
                "Could not find 'node' executable in PATH. Ensure Node.js is installed and on PATH."
            )

        resolved_server_dir = (
            Path(server_dir).resolve()
            if server_dir is not None
            else Path(__file__).resolve().parents[2]
        )
        worker_script = resolved_server_dir / "ai-training" / "workerServer.ts"
        if not worker_script.is_file():
            raise FileNotFoundError(
                f"Worker entrypoint not found at {worker_script}. Check server_dir={resolved_server_dir}."
            )

        self.player_count = int(player_count)
        self.num_workers = int(num_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.total_envs = self.num_workers * self.envs_per_worker
        self.seed = int(seed)
        self.server_dir = resolved_server_dir
        self.encoder_version = int(encoder_version)

        self._workers: list[_WorkerProcess] = []
        self._closed = False
        self._last_batch: Optional[StepBatch] = None

        try:
            # Spawn all worker subprocesses upfront so ts-node initialization runs in parallel
            for w in range(self.num_workers):
                worker_seed = self.seed + w * 100003
                cmd = [
                    node_exe,
                    "-r",
                    "ts-node/register/transpile-only",
                    "ai-training/workerServer.ts",
                    "--players",
                    str(self.player_count),
                    "--num-envs",
                    str(self.envs_per_worker),
                    "--seed",
                    str(worker_seed),
                    "--encoder-version",
                    str(self.encoder_version),
                ]
                self._workers.append(_WorkerProcess(w, cmd, self.server_dir))

            # Handshake in parallel: send info command to all workers, then read all responses
            for worker in self._workers:
                worker.send(_CMD_INFO)

            infos = [worker.read_json_frame() for worker in self._workers]
            info0 = infos[0]

            if "encoderVersion" in info0:
                reported_ev = int(info0["encoderVersion"])
                if reported_ev != self.encoder_version:
                    raise RuntimeError(
                        f"Worker 0 encoderVersion={reported_ev} != requested {self.encoder_version}"
                    )

            self.num_regions = int(info0["numRegions"])
            self.region_feat_dim = int(info0["regionFeatDim"])
            self.global_feat_dim = int(info0["globalFeatDim"])
            self.action_dim = int(info0["actionDim"])
            self.region_ids: list[str] = [str(r) for r in info0["regionIds"]]
            self.house_ids: list[str] = [str(h) for h in info0["houseIds"]]
            self.adjacency: np.ndarray = np.asarray(info0["adjacency"], dtype=np.float32)

            self._validate_infos(infos)

            self._region_elems = self.envs_per_worker * self.num_regions * self.region_feat_dim
            self._region_bytes = 4 * self._region_elems
            self._global_elems = self.envs_per_worker * self.global_feat_dim
            self._global_bytes = 4 * self._global_elems
            self._mask_elems = self.envs_per_worker * self.action_dim
            self._mask_bytes = self._mask_elems
            self._payload_bytes = self._region_bytes + self._global_bytes + self._mask_bytes
        except Exception:
            self.close()
            raise

    def _validate_infos(self, infos: list[dict[str, Any]]) -> None:
        if int(infos[0]["playerCount"]) != self.player_count:
            raise RuntimeError(
                f"Worker 0 playerCount={infos[0]['playerCount']} != {self.player_count}"
            )
        if int(infos[0]["numEnvs"]) != self.envs_per_worker:
            raise RuntimeError(
                f"Worker 0 numEnvs={infos[0]['numEnvs']} != {self.envs_per_worker}"
            )
        if self.adjacency.shape != (self.num_regions, self.num_regions):
            raise RuntimeError(
                f"Expected adjacency shape {(self.num_regions, self.num_regions)}, "
                f"got {self.adjacency.shape}"
            )
        if len(self.region_ids) != self.num_regions:
            raise RuntimeError(
                f"Expected {self.num_regions} regionIds, got {len(self.region_ids)}"
            )
        if len(self.house_ids) != self.player_count:
            raise RuntimeError(
                f"Expected {self.player_count} houseIds, got {len(self.house_ids)}"
            )

        keys = ("playerCount", "numEnvs", "numRegions", "regionFeatDim", "globalFeatDim", "actionDim")
        for w_idx, info in enumerate(infos[1:], start=1):
            for k in keys:
                if info[k] != infos[0][k]:
                    raise RuntimeError(
                        f"Worker {w_idx} metadata mismatch for '{k}': {info[k]} != {infos[0][k]}"
                    )
            if "encoderVersion" in infos[0] and info.get("encoderVersion") != infos[0]["encoderVersion"]:
                raise RuntimeError(
                    f"Worker {w_idx} metadata mismatch for 'encoderVersion': "
                    f"{info.get('encoderVersion')} != {infos[0]['encoderVersion']}"
                )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AgotVecEnv is closed")

    def _decode_worker_into(
        self,
        worker: _WorkerProcess,
        start: int,
        end: int,
        region_obs: np.ndarray,
        global_obs: np.ndarray,
        action_mask: np.ndarray,
        current_player: np.ndarray,
        dones: np.ndarray,
        terminal_rewards: np.ndarray,
        shaping_rewards: np.ndarray,
        winners: np.ndarray,
        rounds: np.ndarray,
        episode_steps: np.ndarray,
    ) -> None:
        meta, payload = worker.read_step_frame(self._payload_bytes)

        current_player[start:end] = meta["currentPlayer"]
        dones[start:end] = meta["dones"]
        terminal_rewards[start:end] = meta["terminalRewards"]
        raw_shaping = meta.get("shapingRewards")
        if raw_shaping is None:
            shaping_rewards[start:end].fill(0.0)
        else:
            shaping_rewards[start:end] = raw_shaping
        winners[start:end] = meta["winners"]
        rounds[start:end] = meta["rounds"]
        episode_steps[start:end] = meta["episodeSteps"]

        reg_view = np.frombuffer(
            payload, dtype=_FLOAT32_LE, count=self._region_elems, offset=0
        ).reshape(self.envs_per_worker, self.num_regions, self.region_feat_dim)
        glob_view = np.frombuffer(
            payload, dtype=_FLOAT32_LE, count=self._global_elems, offset=self._region_bytes
        ).reshape(self.envs_per_worker, self.global_feat_dim)
        mask_view = np.frombuffer(
            payload,
            dtype=np.uint8,
            count=self._mask_elems,
            offset=self._region_bytes + self._global_bytes,
        ).reshape(self.envs_per_worker, self.action_dim)

        region_obs[start:end] = reg_view
        global_obs[start:end] = glob_view
        action_mask[start:end] = mask_view

    def _allocate_empty_batch(self) -> StepBatch:
        return StepBatch(
            region_obs=np.empty(
                (self.total_envs, self.num_regions, self.region_feat_dim), dtype=np.float32
            ),
            global_obs=np.empty((self.total_envs, self.global_feat_dim), dtype=np.float32),
            action_mask=np.empty((self.total_envs, self.action_dim), dtype=np.uint8),
            current_player=np.empty(self.total_envs, dtype=np.int64),
            dones=np.empty(self.total_envs, dtype=np.bool_),
            terminal_rewards=np.empty((self.total_envs, self.player_count), dtype=np.float32),
            shaping_rewards=np.zeros((self.total_envs, self.player_count), dtype=np.float32),
            winners=np.empty(self.total_envs, dtype=np.int64),
            rounds=np.empty(self.total_envs, dtype=np.int64),
            episode_steps=np.empty(self.total_envs, dtype=np.int64),
        )

    @staticmethod
    def _clone_batch(src: StepBatch) -> StepBatch:
        return StepBatch(
            region_obs=src.region_obs.copy(),
            global_obs=src.global_obs.copy(),
            action_mask=src.action_mask.copy(),
            current_player=src.current_player.copy(),
            dones=src.dones.copy(),
            terminal_rewards=src.terminal_rewards.copy(),
            shaping_rewards=src.shaping_rewards.copy(),
            winners=src.winners.copy(),
            rounds=src.rounds.copy(),
            episode_steps=src.episode_steps.copy(),
        )

    def reset(self, env_indices: Optional[Sequence[int]] = None) -> StepBatch:
        """Reset all environments, or a specified subset of global environment indices."""
        self._ensure_open()

        if env_indices is None or self._last_batch is None:
            for worker in self._workers:
                worker.send(_CMD_RESET)

            batch = self._allocate_empty_batch()
            for w_idx, worker in enumerate(self._workers):
                start = w_idx * self.envs_per_worker
                end = start + self.envs_per_worker
                self._decode_worker_into(
                    worker,
                    start,
                    end,
                    batch.region_obs,
                    batch.global_obs,
                    batch.action_mask,
                    batch.current_player,
                    batch.dones,
                    batch.terminal_rewards,
                    batch.shaping_rewards,
                    batch.winners,
                    batch.rounds,
                    batch.episode_steps,
                )
            self._last_batch = batch
            return batch

        per_worker: dict[int, list[int]] = {}
        for raw_idx in env_indices:
            idx = int(raw_idx)
            if idx < 0 or idx >= self.total_envs:
                raise IndexError(f"Environment index {idx} out of bounds [0, {self.total_envs})")
            w_idx = idx // self.envs_per_worker
            local_idx = idx % self.envs_per_worker
            bucket = per_worker.setdefault(w_idx, [])
            if local_idx not in bucket:
                bucket.append(local_idx)

        batch = self._clone_batch(self._last_batch)
        if not per_worker:
            return batch

        # Send reset requests to all affected workers first for parallel execution
        for w_idx, local_indices in per_worker.items():
            cmd = (json.dumps({"cmd": "reset", "envIndices": local_indices}, separators=(",", ":")) + "\n").encode("utf-8")
            self._workers[w_idx].send(cmd)

        for w_idx in per_worker:
            start = w_idx * self.envs_per_worker
            end = start + self.envs_per_worker
            self._decode_worker_into(
                self._workers[w_idx],
                start,
                end,
                batch.region_obs,
                batch.global_obs,
                batch.action_mask,
                batch.current_player,
                batch.dones,
                batch.terminal_rewards,
                batch.shaping_rewards,
                batch.winners,
                batch.rounds,
                batch.episode_steps,
            )

        self._last_batch = batch
        return batch

    def step(self, actions: Union[Sequence[int], np.ndarray]) -> StepBatch:
        """Step all environments in parallel using one integer action per environment."""
        self._ensure_open()

        actions_arr = np.asarray(actions, dtype=np.int64)
        if actions_arr.shape != (self.total_envs,):
            raise ValueError(
                f"Expected actions of shape ({self.total_envs},), got {actions_arr.shape}"
            )

        # Send all step commands before reading any response so all Node workers execute concurrently
        for w_idx, worker in enumerate(self._workers):
            start = w_idx * self.envs_per_worker
            end = start + self.envs_per_worker
            worker_actions = actions_arr[start:end].tolist()
            cmd = (
                json.dumps({"cmd": "step", "actions": worker_actions}, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
            worker.send(cmd)

        batch = self._allocate_empty_batch()
        for w_idx, worker in enumerate(self._workers):
            start = w_idx * self.envs_per_worker
            end = start + self.envs_per_worker
            self._decode_worker_into(
                worker,
                start,
                end,
                batch.region_obs,
                batch.global_obs,
                batch.action_mask,
                batch.current_player,
                batch.dones,
                batch.terminal_rewards,
                batch.shaping_rewards,
                batch.winners,
                batch.rounds,
                batch.episode_steps,
            )

        self._last_batch = batch
        return batch

    def close(self) -> None:
        """Gracefully shut down all Node.js worker subprocesses."""
        if self._closed:
            return
        self._closed = True
        for worker in self._workers:
            try:
                worker.close()
            except Exception:
                pass
        self._workers.clear()

    def __enter__(self) -> AgotVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
