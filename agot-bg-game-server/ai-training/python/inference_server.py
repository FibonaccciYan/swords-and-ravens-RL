from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_bot import build_model_from_checkpoint, resolve_device

_MASK_LOGIT_FILL = -1e9


class InferenceEngine:
    """Thread-safe single-step PyTorch inference wrapper for AgotGraphPolicyValueNet."""

    def __init__(
        self,
        checkpoint_path: str,
        device_str: str = "auto",
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.device = resolve_device(device_str)
        self.deterministic = bool(deterministic)
        self.temperature = float(temperature)
        self._lock = threading.Lock()

        self.model, ckpt = build_model_from_checkpoint(self.checkpoint_path, self.device)
        self.model.eval()

        cfg = ckpt["config"]
        self.encoder_version = int(cfg.get("encoder_version", 1))
        self.player_count = int(cfg["player_count"])
        self.num_regions = int(cfg["num_regions"])
        self.region_feat_dim = int(cfg["region_feat_dim"])
        self.global_feat_dim = int(cfg["global_feat_dim"])
        self.action_dim = int(cfg["action_dim"])

        # Warmup one dummy pass so initial live turn latency is minimal
        with torch.no_grad():
            dummy_reg = torch.zeros(
                1, self.num_regions, self.region_feat_dim, dtype=torch.float32, device=self.device
            )
            dummy_glob = torch.zeros(1, self.global_feat_dim, dtype=torch.float32, device=self.device)
            dummy_mask = torch.ones(1, self.action_dim, dtype=torch.uint8, device=self.device)
            self.model(dummy_reg, dummy_glob, dummy_mask)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    def health_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "device": str(self.device),
            "checkpoint": self.checkpoint_path,
            "encoderVersion": self.encoder_version,
            "playerCount": self.player_count,
            "numRegions": self.num_regions,
            "regionFeatDim": self.region_feat_dim,
            "globalFeatDim": self.global_feat_dim,
            "actionDim": self.action_dim,
            "deterministic": self.deterministic,
            "temperature": self.temperature,
        }

    def act(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()

        reg_arr = np.asarray(payload["regionObs"], dtype=np.float32)
        glob_arr = np.asarray(payload["globalObs"], dtype=np.float32)
        mask_arr = np.asarray(payload["actionMask"], dtype=np.uint8)

        expected_reg_size = self.num_regions * self.region_feat_dim
        if reg_arr.size != expected_reg_size:
            raise ValueError(
                f"regionObs size mismatch: got {reg_arr.size}, expected {expected_reg_size}"
            )
        if glob_arr.size != self.global_feat_dim:
            raise ValueError(
                f"globalObs size mismatch: got {glob_arr.size}, expected {self.global_feat_dim}"
            )
        if mask_arr.size != self.action_dim:
            raise ValueError(
                f"actionMask size mismatch: got {mask_arr.size}, expected {self.action_dim}"
            )

        mask_flat = mask_arr.reshape(-1)
        if int(mask_flat.sum()) <= 0:
            raise ValueError("actionMask has zero legal actions")

        reg_np = np.ascontiguousarray(reg_arr.reshape(1, self.num_regions, self.region_feat_dim))
        glob_np = np.ascontiguousarray(glob_arr.reshape(1, self.global_feat_dim))
        mask_np = np.ascontiguousarray(mask_flat.reshape(1, self.action_dim))

        deterministic = bool(payload.get("deterministic", self.deterministic))
        temperature = float(payload.get("temperature", self.temperature))
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        with self._lock, torch.no_grad():
            reg_t = torch.from_numpy(reg_np).to(self.device)
            glob_t = torch.from_numpy(glob_np).to(self.device)
            mask_t = torch.from_numpy(mask_np).to(self.device)

            logits, values = self.model(reg_t, glob_t, mask_t)
            if temperature != 1.0:
                logits = (logits / temperature).masked_fill(mask_t == 0, _MASK_LOGIT_FILL)

            dist = Categorical(logits=logits)
            if deterministic:
                action = int(logits.argmax(dim=-1).item())
            else:
                action = int(dist.sample().item())

            # Safety fallback if an extreme logit edge case ever picks a masked-out index
            if mask_flat[action] == 0:
                legal_indices = np.flatnonzero(mask_flat)
                action = int(legal_indices[0])

            entropy = float(dist.entropy().item())
            values_list = [float(x) for x in values[0].detach().cpu().tolist()]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "action": action,
            "values": values_list,
            "entropy": entropy,
            "latencyMs": round(latency_ms, 3),
        }

    def eval_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()

        reg_arr = np.asarray(payload["regionObs"], dtype=np.float32)
        glob_arr = np.asarray(payload["globalObs"], dtype=np.float32)
        mask_arr = np.asarray(payload["actionMask"], dtype=np.uint8)

        per_reg = self.num_regions * self.region_feat_dim
        if reg_arr.size == 0 or reg_arr.size % per_reg != 0:
            raise ValueError(
                f"regionObs batch size mismatch: got {reg_arr.size}, expected positive multiple of {per_reg}"
            )
        batch_k = reg_arr.size // per_reg
        if glob_arr.size != batch_k * self.global_feat_dim:
            raise ValueError(
                f"globalObs batch size mismatch: got {glob_arr.size}, expected {batch_k * self.global_feat_dim}"
            )
        if mask_arr.size != batch_k * self.action_dim:
            raise ValueError(
                f"actionMask batch size mismatch: got {mask_arr.size}, expected {batch_k * self.action_dim}"
            )

        reg_np = np.ascontiguousarray(reg_arr.reshape(batch_k, self.num_regions, self.region_feat_dim))
        glob_np = np.ascontiguousarray(glob_arr.reshape(batch_k, self.global_feat_dim))
        mask_np = np.ascontiguousarray(mask_arr.reshape(batch_k, self.action_dim))

        if np.any(mask_np.sum(axis=1) <= 0):
            raise ValueError("actionMask row in eval_batch has zero legal actions")

        temperature = float(payload.get("temperature", 1.0))
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        with self._lock, torch.no_grad():
            reg_t = torch.from_numpy(reg_np).to(self.device)
            glob_t = torch.from_numpy(glob_np).to(self.device)
            mask_t = torch.from_numpy(mask_np).to(self.device)

            logits, values = self.model(reg_t, glob_t, mask_t)
            if temperature != 1.0:
                logits = (logits / temperature).masked_fill(mask_t == 0, _MASK_LOGIT_FILL)

            priors = torch.softmax(logits, dim=-1) * (mask_t > 0).float()
            priors = priors / priors.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            priors_list = priors.detach().cpu().tolist()
            values_list = values.detach().cpu().tolist()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "priors": priors_list,
            "values": values_list,
            "latencyMs": round(latency_ms, 3),
        }


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], engine: InferenceEngine) -> None:
        self.engine = engine
        super().__init__(server_address, handler_cls)


class InferenceRequestHandler(BaseHTTPRequestHandler):
    server: ReusableThreadingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean during live play; errors still log explicitly
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, self.server.engine.health_payload())
            return
        self._send_json(404, {"ok": False, "error": f"Unknown GET path {self.path}"})

    def do_POST(self) -> None:
        if self.path not in ("/act", "/eval_batch"):
            self._send_json(404, {"ok": False, "error": f"Unknown POST path {self.path}"})
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len <= 0:
                self._send_json(400, {"ok": False, "error": "Missing or empty Content-Length"})
                return
            raw_body = self.rfile.read(content_len)
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                self._send_json(400, {"ok": False, "error": "Expected JSON object body"})
                return
            if self.path == "/eval_batch":
                resp = self.server.engine.eval_batch(payload)
            else:
                resp = self.server.engine.act(payload)
            self._send_json(200, resp)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            sys.stderr.write(f"[RL-Inference] Error handling {self.path}: {exc}\n")
            self._send_json(500, {"ok": False, "error": str(exc)})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Localhost HTTP inference server for Swords & Ravens RL checkpoints."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--port", type=int, default=5055, help="HTTP port on 127.0.0.1.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu.")
    parser.add_argument("--deterministic", action="store_true", help="Use argmax policy.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature (> 0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = InferenceEngine(
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        deterministic=args.deterministic,
        temperature=args.temperature,
    )
    server = ReusableThreadingHTTPServer((args.host, args.port), InferenceRequestHandler, engine)
    print(
        f"[RL-Inference] Listening on http://{args.host}:{args.port} | "
        f"device={engine.device} | encoderVersion=v{engine.encoder_version} | "
        f"players={engine.player_count} | actionDim={engine.action_dim} | "
        f"deterministic={engine.deterministic} | temperature={engine.temperature}",
        flush=True,
    )
    print(f"[RL-Inference] Loaded checkpoint: {engine.checkpoint_path}", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[RL-Inference] Shutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
