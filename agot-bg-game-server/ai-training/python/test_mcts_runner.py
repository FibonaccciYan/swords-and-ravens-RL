from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from alphazero_train import (
    RollingAlphaZeroBuffer,
    _save_az_checkpoint,
    train_generation_epochs,
)
from eval_bot import build_model_from_checkpoint, load_checkpoint
from eval_mcts import summarize_mcts_eval
from mcts_runner import (
    DEFAULT_MCTS_SEARCH_PHASES,
    BatchedGpuEvaluator,
    MctsGameSpec,
    MctsSample,
    MctsSearchConfig,
    MctsWorkerClient,
    extract_future_world_model_targets,
    generate_alphazero_selfplay_episodes,
    read_frame,
    run_parallel_mcts_games,
    write_frame,
)
from model import AgotGraphPolicyValueNet
from ppo_train import _make_grad_scaler
from record_mcts_matches import save_recorded_match

_UINT32_LE = struct.Struct("<I")
_V3_CKPT = _SERVER_DIR / "ai-training" / "checkpoints" / "3p_4070ti_v3" / "latest.pt"
_V1_CKPT = _SERVER_DIR / "ai-training" / "checkpoints" / "3p_4070ti_v1" / "latest.pt"

_NUM_REGIONS = 42
_REGION_FEAT_DIM = 40
_GLOBAL_FEAT_DIM = 136
_ACTION_DIM = 97
_PLAYER_COUNT = 3
_HOUSE_IDS = ["baratheon", "lannister", "stark"]
_REGION_IDS = [f"region_{i:02d}" for i in range(_NUM_REGIONS)]


def _mock_read_exact(stream: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        c = stream.read(rem)
        if not c:
            raise EOFError(f"Unexpected EOF (wanted {n}, got {n - rem})")
        chunks.append(c)
        rem -= len(c)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _mock_write_frame(stream: Any, meta: dict[str, Any], payload: bytes = b"") -> None:
    jb = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    stream.write(_UINT32_LE.pack(len(jb)) + jb + payload)
    stream.flush()


def _mock_read_frame(stream: Any, expected_payload_fn: Any) -> tuple[dict[str, Any], bytes]:
    hdr = _mock_read_exact(stream, 4)
    (jlen,) = _UINT32_LE.unpack(hdr)
    jbytes = _mock_read_exact(stream, jlen)
    meta = json.loads(jbytes.decode("utf-8"))
    plen = int(expected_payload_fn(meta))
    payload = _mock_read_exact(stream, plen) if plen > 0 else b""
    return meta, payload


def _make_obs_payload(rng: np.random.Generator, legal_indices: list[int], batch_size: int = 1) -> bytes:
    regs = rng.normal(0.0, 0.5, size=(batch_size, _NUM_REGIONS, _REGION_FEAT_DIM)).astype("<f4")
    # Populate valid controller one-hot slice [6+P : 6+2P+1] = [9:13]
    regs[:, :, 9:13] = 0.0
    ctrl_ids = rng.integers(0, _PLAYER_COUNT + 1, size=(batch_size, _NUM_REGIONS))
    for b in range(batch_size):
        regs[b, np.arange(_NUM_REGIONS), 9 + ctrl_ids[b]] = 1.0
    globs = rng.uniform(0.0, 0.5, size=(batch_size, _GLOBAL_FEAT_DIM)).astype("<f4")
    masks = np.zeros((batch_size, _ACTION_DIM), dtype=np.uint8)
    for row in range(batch_size):
        masks[row, legal_indices] = 1
    if batch_size == 1:
        return regs[0].tobytes() + globs[0].tobytes() + masks[0].tobytes()
    return regs.tobytes() + globs.tobytes() + masks.tobytes()


def run_mock_worker(args: argparse.Namespace) -> None:
    """In-process mock mctsWorker speaking the exact uniform binary wire protocol."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    rng = np.random.default_rng(args.seed)
    adj = np.eye(_NUM_REGIONS, dtype=np.float32)
    for i in range(_NUM_REGIONS - 1):
        adj[i, i + 1] = 1.0
        adj[i + 1, i] = 1.0

    game_seed = args.seed
    ep_step = 0
    rounds = 1
    log_count = 1
    current_player = 0
    seat_names = ["P0", "P1", "P2"]
    done = False
    winner = -1
    last_legal = [0, 1, 15, 20]

    def phase_and_legal(step_idx: int) -> tuple[int, list[int]]:
        if step_idx == 0:
            return 0, [0, 1, 15, 20]  # PLACE_ORDER -> MCTS
        if step_idx == 1:
            return 18, [2, 16, 25]  # RESOLVE_TIES -> skipped unless --all-phases
        if step_idx == 2:
            return 7, [18]  # MARCH_PICK_ORIGIN -> 1 legal action fast step
        if step_idx == 3:
            return 11, [15 + _NUM_REGIONS + 0, 15 + _NUM_REGIONS + 1, 15 + _NUM_REGIONS + 2]
        if step_idx == 4:
            return 17, [15 + _NUM_REGIONS + 7, 15 + _NUM_REGIONS + 8, 15 + _NUM_REGIONS + 9]
        return 10, [15, 16, 17, 96]

    def expected_cmd_payload(cmd_meta: dict[str, Any]) -> int:
        if cmd_meta.get("cmd") == "eval_res":
            k = int(cmd_meta["batchSize"])
            return k * (_ACTION_DIM * 4 + _PLAYER_COUNT * 4)
        return 0

    def emit_state() -> None:
        nonlocal last_legal
        if done:
            micro_phase = 0
            legal: list[int] = []
            cp = -1
            payload = _make_obs_payload(rng, [], batch_size=1)
        else:
            micro_phase, legal = phase_and_legal(ep_step)
            cp = current_player
            payload = _make_obs_payload(rng, legal, batch_size=1)
        last_legal = legal
        term = [0.0, 0.0, 0.0]
        if done and 0 <= winner < _PLAYER_COUNT:
            term = [-1.0, -1.0, -1.0]
            term[winner] = 1.0
        _mock_write_frame(
            stdout,
            {
                "type": "state",
                "currentPlayer": cp,
                "microPhase": micro_phase,
                "done": done,
                "terminalRewards": term,
                "winner": winner,
                "rounds": rounds,
                "episodeSteps": ep_step,
                "logCount": log_count,
                "legalCount": len(legal),
            },
            payload,
        )

    while True:
        try:
            cmd_meta, _ = _mock_read_frame(stdin, expected_cmd_payload)
        except EOFError:
            break

        cmd = cmd_meta.get("cmd")
        if cmd == "info":
            _mock_write_frame(
                stdout,
                {
                    "type": "info",
                    "playerCount": args.players,
                    "numRegions": _NUM_REGIONS,
                    "regionFeatDim": _REGION_FEAT_DIM,
                    "globalFeatDim": _GLOBAL_FEAT_DIM,
                    "actionDim": _ACTION_DIM,
                    "encoderVersion": args.encoder_version,
                    "regionIds": _REGION_IDS,
                    "houseIds": _HOUSE_IDS,
                    "adjacency": adj.tolist(),
                },
            )
        elif cmd == "reset":
            game_seed = int(cmd_meta.get("seed", 42))
            rng = np.random.default_rng(game_seed)
            seat_names = list(cmd_meta.get("seatNames") or ["P0", "P1", "P2"])
            ep_step = 0
            rounds = 1
            log_count = 1
            current_player = game_seed % _PLAYER_COUNT
            done = False
            winner = -1
            emit_state()
        elif cmd == "step":
            action = int(cmd_meta["action"])
            if not done and action not in last_legal:
                sys.stderr.write(f"Illegal action {action}, legal={last_legal}\n")
                sys.exit(2)
            ep_step += 1
            if args.crash_at_step >= 0 and ep_step >= args.crash_at_step:
                sys.stderr.write("CRASH_REASON_MARKER: intentional test crash\n")
                sys.stderr.flush()
                sys.exit(17)
            if ep_step % 2 == 0:
                log_count += 1
            if ep_step % 3 == 0:
                rounds += 1
            current_player = (current_player + 1) % _PLAYER_COUNT
            if ep_step >= args.max_game_steps:
                done = True
                winner = int(game_seed % _PLAYER_COUNT)
            emit_state()
        elif cmd == "search_start":
            if args.require_lookahead:
                if cmd_meta.get("searchMode") != "lookahead":
                    sys.stderr.write(f"Expected searchMode='lookahead', got {cmd_meta!r}\n")
                    sys.exit(4)
                for req_key in (
                    "topK",
                    "horizon",
                    "rolloutsPerAction",
                    "simRolloutsOnHidden",
                    "piklTemp",
                    "rolloutSampleTemp",
                ):
                    if req_key not in cmd_meta:
                        sys.stderr.write(f"Missing lookahead key {req_key} in {cmd_meta!r}\n")
                        sys.exit(5)
            sims = int(cmd_meta["sims"])
            leaf_batch = max(1, int(cmd_meta["leafBatch"]))
            batches = [1, min(leaf_batch, max(1, sims // 4))]
            last_priors = None
            last_values = None
            for k in batches:
                obs_payload = _make_obs_payload(rng, last_legal, batch_size=k)
                _mock_write_frame(stdout, {"type": "eval_req", "batchSize": k}, obs_payload)
                res_meta, res_payload = _mock_read_frame(stdin, expected_cmd_payload)
                if res_meta.get("cmd") != "eval_res":
                    raise RuntimeError(f"Expected eval_res, got {res_meta}")
                rk = int(res_meta["batchSize"])
                p_bytes = rk * _ACTION_DIM * 4
                last_priors = np.frombuffer(
                    res_payload, dtype="<f4", count=rk * _ACTION_DIM, offset=0
                ).reshape(rk, _ACTION_DIM)
                last_values = np.frombuffer(
                    res_payload, dtype="<f4", count=rk * _PLAYER_COUNT, offset=p_bytes
                ).reshape(rk, _PLAYER_COUNT)
                time.sleep(0.002)

            assert last_priors is not None and last_values is not None
            pi_mcts = np.zeros((_ACTION_DIM,), dtype="<f4")
            for idx in last_legal:
                pi_mcts[idx] = float(last_priors[0, idx])
            s = float(pi_mcts.sum())
            if s > 0:
                pi_mcts /= s
            else:
                pi_mcts[last_legal[0]] = 1.0
            best_action = int(last_legal[int(np.argmax(pi_mcts[last_legal]))])
            if args.scalar_root_q:
                root_q: Any = float(last_values[0, current_player])
            else:
                root_q = [float(x) for x in last_values[0].tolist()]

            _mock_write_frame(
                stdout,
                {
                    "type": "search_done",
                    "bestAction": best_action,
                    "rootQ": root_q,
                    "totalSims": sims,
                    "avgDepth": 3.5,
                    "elapsedMs": 2.0,
                },
                pi_mcts.tobytes(),
            )
        elif cmd == "export":
            standings = [
                {
                    "houseId": _HOUSE_IDS[i],
                    "userName": seat_names[i] if i < len(seat_names) else _HOUSE_IDS[i],
                    "victoryPoints": 7 if i == winner else 2,
                    "controlledLandRegions": 5 if i == winner else 2,
                    "supplyLevel": 3,
                    "powerTokens": 4,
                    "ironThronePos": i + 1,
                }
                for i in range(_PLAYER_COUNT)
            ]
            _mock_write_frame(
                stdout,
                {
                    "type": "export",
                    "serializedGame": {
                        "id": "mock-game",
                        "childGameState": {"type": "ingame"},
                        "seatNames": seat_names,
                    },
                    "finalStandings": standings,
                    "winnerHouseId": _HOUSE_IDS[winner] if 0 <= winner < _PLAYER_COUNT else None,
                    "rounds": rounds,
                    "winType": "instant_7_castles" if rounds < 10 else "round_10_tiebreaker",
                },
            )
        elif cmd == "close":
            sys.exit(0)
        else:
            sys.stderr.write(f"Unknown cmd: {cmd}\n")
            sys.exit(3)


def test_binary_framing() -> None:
    print("[1/5] Testing uniform binary wire framing (write_frame / read_frame)...")
    buf = io.BytesIO()
    priors = np.array([[0.25, 0.75, 0.0]], dtype="<f4")
    values = np.array([[0.5, -0.25, -0.25]], dtype="<f4")
    payload = priors.tobytes() + values.tobytes()
    meta = {"cmd": "eval_res", "batchSize": 1}
    write_frame(buf, meta, payload)

    raw = buf.getvalue()
    (json_len,) = struct.unpack("<I", raw[:4])
    expected_json = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    assert json_len == len(expected_json)
    assert raw[4 : 4 + json_len] == expected_json
    assert raw[4 + json_len :] == payload

    buf.seek(0)
    got_meta, got_payload = read_frame(buf, lambda m: int(m["batchSize"]) * (3 * 4 + 3 * 4))
    assert got_meta == meta and got_payload == payload

    r_fd, w_fd = os.pipe()
    with os.fdopen(r_fd, "rb") as rf, os.fdopen(w_fd, "wb") as wf:
        write_frame(wf, {"cmd": "info"})
        wf.close()
        m2, p2 = read_frame(rf, lambda _m: 0)
        assert m2 == {"cmd": "info"} and p2 == b""

    bad = io.BytesIO(struct.pack("<I", 0))
    try:
        read_frame(bad, lambda _m: 0)
        raise AssertionError("Expected ValueError for json_len == 0")
    except ValueError:
        pass
    print("  PASS: binary framing verified.")


def test_batched_gpu_evaluator() -> None:
    print("[2/5] Testing BatchedGpuEvaluator (CUDA BF16, masked softmax, prefix slicing)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_v3, _ = build_model_from_checkpoint(_V3_CKPT, device)
    ev_v3 = BatchedGpuEvaluator(model_v3, device=device, use_bf16=True, warmup=True)

    rng = np.random.default_rng(123)
    for b in (0, 1, 7, 16):
        reg = rng.normal(0.0, 1.0, size=(b, 42, 40)).astype(np.float32)
        glob = rng.normal(0.0, 1.0, size=(b, 136)).astype(np.float32)
        mask = np.zeros((b, 97), dtype=np.uint8)
        for i in range(b):
            mask[i, [0, 3, 15 + i, 96]] = 1
        priors, vals = ev_v3.evaluate(reg, glob, mask)
        assert priors.shape == (b, 97) and priors.dtype == np.float32
        assert vals.shape == (b, 3) and vals.dtype == np.float32
        if b > 0:
            assert np.isfinite(priors).all() and np.isfinite(vals).all()
            assert np.all(priors[mask == 0] == 0.0), "Illegal actions must receive exact 0.0 prior"
            assert np.allclose(priors.sum(axis=1), 1.0, atol=1e-5), "Priors must sum to 1.0"
            assert np.all((vals >= -1.0001) & (vals <= 1.0001))

    zero_mask = np.zeros((2, 97), dtype=np.uint8)
    p_zero, v_zero = ev_v3.evaluate(
        np.zeros((2, 42, 40), dtype=np.float32),
        np.zeros((2, 136), dtype=np.float32),
        zero_mask,
    )
    assert np.isfinite(p_zero).all() and np.all(p_zero == 0.0)
    assert np.isfinite(v_zero).all()

    reg_a = rng.normal(0.0, 1.0, size=(5, 42, 40)).astype(np.float32)
    glob_a = rng.normal(0.0, 1.0, size=(5, 136)).astype(np.float32)
    mask_a = np.zeros((5, 97), dtype=np.uint8)
    for i in range(5):
        mask_a[i, [1, 17 + i, 95]] = 1
    acts_det, vals_det = ev_v3.act(reg_a, glob_a, mask_a, deterministic=True)
    acts_sto, _ = ev_v3.act(reg_a, glob_a, mask_a, deterministic=False, temperature=0.7, rng=rng)
    for i in range(5):
        assert mask_a[i, acts_det[i]] == 1
        assert mask_a[i, acts_sto[i]] == 1
    assert vals_det.shape == (5, 3)

    if _V1_CKPT.is_file():
        model_v1, _ = build_model_from_checkpoint(_V1_CKPT, device)
        ev_v1 = BatchedGpuEvaluator(model_v1, device=device, use_bf16=True, warmup=True)
        p_v1, v_v1 = ev_v1.evaluate(reg_a, glob_a, mask_a)
        assert p_v1.shape == (5, 97) and v_v1.shape == (5, 3)
        assert np.allclose(p_v1.sum(axis=1), 1.0, atol=1e-5)
        acts_v1, _ = ev_v1.act(reg_a, glob_a, mask_a, deterministic=True)
        assert all(mask_a[i, acts_v1[i]] == 1 for i in range(5))
        print(
            f"  PASS: v1 prefix slicing verified ({ev_v1.region_feat_dim}/{ev_v1.global_feat_dim} <- 40/136)."
        )

    print(f"  PASS: BatchedGpuEvaluator verified on {device} (bf16={ev_v3.use_bf16}).")


def test_single_worker_client_and_crash() -> None:
    print("[3/5] Testing MctsWorkerClient single-worker protocol + stderr crash capture...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_v3, _ = build_model_from_checkpoint(_V3_CKPT, device)
    ev = BatchedGpuEvaluator(model_v3, device=device, use_bf16=True, warmup=True)

    cmd = [sys.executable, str(Path(__file__).resolve()), "--mock-worker", "--players", "3", "--encoder-version", "2", "--seed", "77"]
    with MctsWorkerClient(player_count=3, encoder_version=2, seed=77, cmd=cmd, worker_id=0) as w:
        assert w.info["type"] == "info"
        assert w.num_regions == 42 and w.region_feat_dim == 40 and w.global_feat_dim == 136 and w.action_dim == 97
        assert w.house_ids == ["baratheon", "lannister", "stark"]

        st, reg, glob, mask = w.reset(seed=100, seat_names=["MCTS", "Opp1", "Opp2"])
        assert st["type"] == "state" and reg.shape == (42, 40) and glob.shape == (136,) and mask.shape == (97,)

        cfg = MctsSearchConfig(sims=12, c_puct=1.5, max_depth=16, leaf_batch=3, fpu_reduction=0.1)
        w.start_search(cfg)
        search_done_meta = None
        eval_count = 0
        while True:
            meta, payload = w.recv_frame()
            if meta["type"] == "eval_req":
                eval_count += 1
                k = int(meta["batchSize"])
                r_k, g_k, m_k = w.decode_eval_req_payload(payload, k)
                p_k, v_k = ev.evaluate(r_k, g_k, m_k)
                w.send_eval_res(p_k, v_k)
            elif meta["type"] == "search_done":
                search_done_meta = meta
                pi = w.decode_search_done_payload(payload)
                assert pi.shape == (97,) and abs(float(pi.sum()) - 1.0) < 1e-4
                break
            else:
                raise AssertionError(f"Unexpected frame {meta}")
        assert eval_count == 2 and search_done_meta is not None
        st2, _, _, _ = w.step(int(search_done_meta["bestAction"]))
        assert st2["episodeSteps"] == 1
        exp = w.export_game()
        assert exp["type"] == "export" and "serializedGame" in exp and len(exp["finalStandings"]) == 3

    crash_cmd = [sys.executable, str(Path(__file__).resolve()), "--mock-worker", "--crash-at-step", "2"]
    with MctsWorkerClient(player_count=3, encoder_version=2, seed=77, cmd=crash_cmd, worker_id=9) as cw:
        cw.reset(seed=1, seat_names=["A", "B", "C"])
        cw.step(0)
        try:
            cw.step(2)
            raise AssertionError("Expected RuntimeError when mock worker crashes")
        except RuntimeError as exc:
            assert "CRASH_REASON_MARKER" in str(exc), f"Missing stderr marker in error: {exc}"
    print("  PASS: MctsWorkerClient single-worker + stderr crash capture verified.")


def test_parallel_coordinator_and_recording() -> None:
    print("[4/5] Testing dynamic-batching coordinator across 4 parallel workers + recording...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_v3, _ = build_model_from_checkpoint(_V3_CKPT, device)
    ev_v3 = BatchedGpuEvaluator(model_v3, device=device, use_bf16=True, warmup=True)

    opp_ev = None
    if _V1_CKPT.is_file():
        model_v1, _ = build_model_from_checkpoint(_V1_CKPT, device)
        opp_ev = BatchedGpuEvaluator(model_v1, device=device, use_bf16=True, warmup=True)

    controllers_cycle = [
        ["mcts", "raw_self", "raw_self"],
        ["macro_defense", "mcts", "macro_defense"],
        ["heuristic", "heuristic", "mcts"],
        ["mcts", "random", "random"],
        ["mcts", "mcts", "mcts"],
        ["checkpoint" if opp_ev else "raw_self", "mcts", "checkpoint" if opp_ev else "raw_self"],
    ]
    specs = []
    for i in range(9):
        ctrls = controllers_cycle[i % len(controllers_cycle)]
        mcts_seat = i % 3 if ctrls != ["mcts", "mcts", "mcts"] else 0
        specs.append(
            MctsGameSpec(
                game_index=i,
                seed=2026 + i * 1009,
                seat_controllers=ctrls,
                seat_names=[f"Seat_{i}_{s}" for s in range(3)],
                metadata={
                    "mcts_seat": mcts_seat,
                    "mode": "vs_raw",
                    "category": "rl_mcts_vs_raw",
                    "match_idx_1based": i + 1,
                },
            )
        )

    samples: list[MctsSample] = []
    this_file = str(Path(__file__).resolve())

    def factory(wid: int, wseed: int) -> MctsWorkerClient:
        cmd = [sys.executable, this_file, "--mock-worker", "--players", "3", "--encoder-version", "2", "--seed", str(wseed)]
        return MctsWorkerClient(player_count=3, encoder_version=2, seed=wseed, cmd=cmd, worker_id=wid)

    res = run_parallel_mcts_games(
        game_specs=specs,
        primary_evaluator=ev_v3,
        search_cfg=MctsSearchConfig(sims=16, leaf_batch=4, max_depth=12),
        num_workers=4,
        encoder_version=2,
        opponent_evaluator=opp_ev,
        search_phases=DEFAULT_MCTS_SEARCH_PHASES,
        collect_exports=True,
        record_timeline=True,
        on_mcts_sample=samples.append,
        coalesce_timeout_ms=4.0,
        worker_factory=factory,
    )

    assert len(res["games"]) == 9
    assert res["total_searches"] > 0
    assert len(samples) == res["total_searches"]
    assert res["avg_eval_batch"] > 1.0, f"Expected GPU batch coalescing, got avg_eval_batch={res['avg_eval_batch']}"

    for smp in samples:
        assert smp.region_obs.shape == (42, 40)
        assert smp.global_obs.shape == (136,)
        assert smp.action_mask.shape == (97,)
        assert smp.pi_mcts.shape == (97,)
        assert smp.root_q.shape == (3,)
        assert smp.action_mask[smp.best_action] == 1
        assert smp.micro_phase in DEFAULT_MCTS_SEARCH_PHASES

    eval_summary = summarize_mcts_eval(res, specs)
    assert eval_summary["games_played"] == 9

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        for g in res["games"]:
            assert len(g["value_timeline"]) >= 2
            saved = save_recorded_match(
                game_result=g,
                house_ids=res["house_ids"],
                ckpt_label="3p_4070ti_v3/latest.pt",
                search_cfg=MctsSearchConfig(sims=16, leaf_batch=4, max_depth=12),
                out_dir=out_dir,
            )
            meta_json = json.loads(Path(saved["metaPath"]).read_text(encoding="utf-8"))
            game_json = json.loads(Path(saved["gamePath"]).read_text(encoding="utf-8"))
            assert meta_json["category"] == "rl_mcts_vs_raw"
            assert meta_json["sims"] == 16
            assert len(meta_json["valueTimeline"]) == len(g["value_timeline"])
            assert "childGameState" in game_json

    scalar_samples: list[MctsSample] = []

    def scalar_factory(wid: int, wseed: int) -> MctsWorkerClient:
        cmd = [
            sys.executable,
            this_file,
            "--mock-worker",
            "--players",
            "3",
            "--encoder-version",
            "2",
            "--seed",
            str(wseed),
            "--scalar-root-q",
        ]
        return MctsWorkerClient(player_count=3, encoder_version=2, seed=wseed, cmd=cmd, worker_id=wid)

    res_all = run_parallel_mcts_games(
        game_specs=[MctsGameSpec(game_index=0, seed=101, seat_controllers=["mcts", "mcts", "mcts"])],
        primary_evaluator=ev_v3,
        search_cfg=MctsSearchConfig(sims=8, leaf_batch=2),
        num_workers=1,
        search_phases=None,
        record_timeline=True,
        on_mcts_sample=scalar_samples.append,
        worker_factory=scalar_factory,
    )
    assert any(s.micro_phase == 18 for s in scalar_samples), "Expected phase 18 to be searched with search_phases=None"
    assert len(res_all["games"][0]["value_timeline"]) >= 2

    # Verify search_mode='puct' backwards compatibility vs search_mode='lookahead' wire payloads & execution
    puct_cmd = MctsSearchConfig().to_command()
    assert "searchMode" not in puct_cmd and "topK" not in puct_cmd

    la_cfg = MctsSearchConfig(
        search_mode="lookahead",
        top_k=6,
        horizon=20,
        rollouts_per_action=1,
        sim_rollouts_on_hidden=2,
        pikl_temp=0.08,
        rollout_sample_temp=0.5,
    )
    la_cmd = la_cfg.to_command()
    assert la_cmd["searchMode"] == "lookahead"
    assert la_cmd["topK"] == 6
    assert la_cmd["horizon"] == 20
    assert la_cmd["rolloutsPerAction"] == 1
    assert la_cmd["simRolloutsOnHidden"] == 2
    assert abs(la_cmd["piklTemp"] - 0.08) < 1e-9
    assert abs(la_cmd["rolloutSampleTemp"] - 0.5) < 1e-9
    assert MctsSearchConfig.from_any(la_cmd) == la_cfg

    la_specs = [
        MctsGameSpec(
            game_index=0,
            seed=777,
            seat_controllers=["mcts", "raw_self", "raw_self"],
            seat_names=["MCTS_Bot", "RawRL_1", "RawRL_2"],
            metadata={
                "mcts_seat": 0,
                "mode": "vs_raw",
                "category": "rl_mcts_vs_raw",
                "match_idx_1based": 1,
            },
        )
    ]

    def la_factory(wid: int, wseed: int) -> MctsWorkerClient:
        cmd = [
            sys.executable,
            this_file,
            "--mock-worker",
            "--players",
            "3",
            "--encoder-version",
            "2",
            "--seed",
            str(wseed),
            "--require-lookahead",
        ]
        return MctsWorkerClient(player_count=3, encoder_version=2, seed=wseed, cmd=cmd, worker_id=wid)

    res_la = run_parallel_mcts_games(
        game_specs=la_specs,
        primary_evaluator=ev_v3,
        search_cfg=la_cfg,
        num_workers=1,
        collect_exports=True,
        record_timeline=True,
        worker_factory=la_factory,
    )
    assert res_la["total_searches"] > 0
    la_eval_summary = summarize_mcts_eval(res_la, la_specs, search_cfg=la_cfg)
    assert la_eval_summary["search_mode"] == "lookahead"
    assert la_eval_summary["lookahead"]["horizon"] == 20
    with tempfile.TemporaryDirectory() as tmpdir:
        saved_la = save_recorded_match(
            game_result=res_la["games"][0],
            house_ids=res_la["house_ids"],
            ckpt_label="3p_4070ti_v3/latest.pt",
            search_cfg=la_cfg,
            out_dir=Path(tmpdir),
        )
        meta_la = json.loads(Path(saved_la["metaPath"]).read_text(encoding="utf-8"))
        assert meta_la["searchMode"] == "lookahead"
        assert meta_la["topK"] == 6 and meta_la["horizon"] == 20
        assert meta_la["rolloutsPerAction"] == 1 and meta_la["simRolloutsOnHidden"] == 2
        assert abs(meta_la["piklTemp"] - 0.08) < 1e-9
        assert abs(meta_la["rolloutSampleTemp"] - 0.5) < 1e-9

    print(
        f"  PASS: coordinator verified (9 games, {res['total_searches']} searches, "
        f"avg_eval_batch={res['avg_eval_batch']:.2f} leaves/batch, lookahead mode verified)."
    )


def test_parallel_crash_propagation() -> None:
    print("[5/5] Testing parallel coordinator fail-fast on worker crash...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_v3, _ = build_model_from_checkpoint(_V3_CKPT, device)
    ev_v3 = BatchedGpuEvaluator(model_v3, device=device, use_bf16=True, warmup=True)

    specs = [MctsGameSpec(game_index=i, seed=10 + i, seat_controllers=["mcts", "mcts", "mcts"]) for i in range(4)]
    this_file = str(Path(__file__).resolve())

    def crash_factory(wid: int, wseed: int) -> MctsWorkerClient:
        extra = ["--crash-at-step", "2"] if wid == 1 else []
        cmd = [sys.executable, this_file, "--mock-worker", "--players", "3", "--encoder-version", "2", "--seed", str(wseed), *extra]
        return MctsWorkerClient(player_count=3, encoder_version=2, seed=wseed, cmd=cmd, worker_id=wid)

    try:
        run_parallel_mcts_games(
            game_specs=specs,
            primary_evaluator=ev_v3,
            search_cfg=MctsSearchConfig(sims=8, leaf_batch=2),
            num_workers=4,
            worker_factory=crash_factory,
        )
        raise AssertionError("Expected RuntimeError when worker 1 crashed")
    except RuntimeError as exc:
        assert "CRASH_REASON_MARKER" in str(exc), f"Missing crash marker: {exc}"
    print("  PASS: parallel crash propagation verified (clean teardown, zero hang).")


def test_alphazero_selfplay_and_aux_training() -> None:
    print("[6/6] Testing AlphaZero self-play trajectories, aux targets, buffer, and training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_ckpt = load_checkpoint(_V3_CKPT, map_location=device)
    cfg = dict(v3_ckpt["config"])
    cfg["enable_aux_heads"] = True

    model = AgotGraphPolicyValueNet(
        num_regions=int(cfg["num_regions"]),
        region_feat_dim=int(cfg["region_feat_dim"]),
        global_feat_dim=int(cfg["global_feat_dim"]),
        action_dim=int(cfg["action_dim"]),
        player_count=int(cfg["player_count"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        adjacency=cfg.get("adjacency"),
        enable_aux_heads=True,
    ).to(device)
    incompat = model.load_state_dict(v3_ckpt["model_state_dict"], strict=False)
    assert not incompat.unexpected_keys
    assert all(
        k.startswith("aux_region_ctrl_head.") or k.startswith("aux_house_econ_head.")
        for k in incompat.missing_keys
    )

    ev = BatchedGpuEvaluator(model, device=device, use_bf16=True, warmup=True)
    this_file = str(Path(__file__).resolve())

    def sp_factory(wid: int, wseed: int) -> MctsWorkerClient:
        cmd = [
            sys.executable,
            this_file,
            "--mock-worker",
            "--players",
            "3",
            "--encoder-version",
            "2",
            "--seed",
            str(wseed),
            "--max-game-steps",
            "12",
        ]
        return MctsWorkerClient(player_count=3, encoder_version=2, seed=wseed, cmd=cmd, worker_id=wid)

    sp_res = generate_alphazero_selfplay_episodes(
        primary_evaluator=ev,
        search_cfg=MctsSearchConfig(search_mode="lookahead", top_k=4, horizon=10),
        num_games=4,
        num_workers=2,
        full_search_prob=0.5,
        early_temp=0.45,
        late_temp=0.15,
        future_offset=4,
        worker_factory=sp_factory,
    )
    episodes = sp_res["episodes"]
    assert len(episodes) == 4
    for ep in episodes:
        l_steps = ep["region_obs"].shape[0]
        assert l_steps == 12
        assert ep["future_region_ctrl"].shape == (l_steps, 42)
        assert ep["future_region_ctrl"].dtype == np.int64
        assert int(ep["future_region_ctrl"].min()) >= 0 and int(ep["future_region_ctrl"].max()) <= 3
        assert ep["future_house_econ"].shape == (l_steps, 3, 3)
        assert np.isfinite(ep["future_house_econ"]).all()
        assert ep["has_policy_target"].dtype == bool

    buf = RollingAlphaZeroBuffer(max_gens=2)
    bstats = buf.add_episodes(episodes, value_blend=0.4)
    assert bstats["new_samples"] == 48 and bstats["buffer_samples"] == 48
    dataset = buf.materialize()

    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
    scaler = _make_grad_scaler(device, use_amp=True)
    tstats = train_generation_epochs(
        model=model,
        optimizer=opt,
        scaler=scaler,
        dataset=dataset,
        device=device,
        use_amp=True,
        epochs=2,
        batch_size=16,
        aux_coef=0.25,
        max_grad_norm=0.5,
        rng=np.random.default_rng(7),
    )
    assert all(np.isfinite(v) for v in tstats.values())

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_p = Path(tmpdir) / "v4_test.pt"
        _save_az_checkpoint(
            ckpt_p,
            model=model,
            optimizer=opt,
            scaler=scaler,
            config=cfg,
            total_steps=48,
            gen=1,
            total_games=4,
            best_eval_wr=0.5,
            best_macro_wr=0.6,
        )
        reloaded, r_meta = build_model_from_checkpoint(ckpt_p, device)
        assert reloaded.enable_aux_heads is True
        assert int(r_meta["update"]) == 1 and int(r_meta["total_games"]) == 4

    print(
        f"  PASS: AlphaZero self-play + aux training verified "
        f"(policy_ce={tstats['policy_loss']:.3f}, top1={tstats['policy_top1_acc']*100:.1f}%, "
        f"aux_acc={tstats['aux_region_acc']*100:.1f}%)."
    )

    # Verify mixed self-play (self_play + vs_macro + vs_pfsp) + KL anchor loss
    anchor = AgotGraphPolicyValueNet(
        num_regions=int(cfg["num_regions"]),
        region_feat_dim=int(cfg["region_feat_dim"]),
        global_feat_dim=int(cfg["global_feat_dim"]),
        action_dim=int(cfg["action_dim"]),
        player_count=int(cfg["player_count"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        adjacency=cfg.get("adjacency"),
        enable_aux_heads=True,
    ).to(device)
    anchor.load_state_dict(model.state_dict())
    anchor.eval()

    pfsp_ev = BatchedGpuEvaluator(anchor, device=device, use_bf16=True, warmup=True)
    mix_res = generate_alphazero_selfplay_episodes(
        primary_evaluator=ev,
        search_cfg=MctsSearchConfig(search_mode="lookahead", top_k=4, horizon=10),
        num_games=6,
        num_workers=2,
        full_search_prob=1.0,
        macro_game_frac=0.33,
        pfsp_game_frac=0.33,
        pfsp_evaluator=pfsp_ev,
        future_offset=4,
        worker_factory=sp_factory,
    )
    assert mix_res["game_counts"] == {"self_play": 2, "vs_macro": 2, "vs_pfsp": 2}
    for ep in mix_res["episodes"]:
        if ep["selfplay_mode"] in ("vs_macro", "vs_pfsp"):
            c_seat = int(ep["champion_seat"])
            has_pi = ep["has_policy_target"]
            cp_arr = ep["current_player"]
            assert np.all(cp_arr[has_pi] == c_seat), "Opponent steps must NEVER have has_policy_target=True"
            assert not np.any(has_pi[cp_arr != c_seat])

    mix_buf = RollingAlphaZeroBuffer(max_gens=2)
    mix_buf.add_episodes(mix_res["episodes"], value_blend=0.4)
    kl_stats = train_generation_epochs(
        model=model,
        optimizer=opt,
        scaler=scaler,
        dataset=mix_buf.materialize(),
        device=device,
        use_amp=True,
        epochs=1,
        batch_size=16,
        aux_coef=0.25,
        max_grad_norm=0.5,
        rng=np.random.default_rng(11),
        anchor_model=anchor,
        kl_anchor_coef=0.05,
    )
    assert np.isfinite(kl_stats["kl_anchor"]) and kl_stats["kl_anchor"] >= 0.0
    print(f"  PASS: mixed self-play (self/macro/pfsp) + KL anchor verified (kl={kl_stats['kl_anchor']:.5f}).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock-worker", action="store_true")
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--encoder-version", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crash-at-step", type=int, default=-1)
    parser.add_argument("--scalar-root-q", action="store_true")
    parser.add_argument("--require-lookahead", action="store_true")
    parser.add_argument("--max-game-steps", type=int, default=8)
    args = parser.parse_args()

    if args.mock_worker:
        run_mock_worker(args)
        return

    test_binary_framing()
    test_batched_gpu_evaluator()
    test_single_worker_client_and_crash()
    test_parallel_coordinator_and_recording()
    test_parallel_crash_propagation()
    test_alphazero_selfplay_and_aux_training()
    print("\nALL_MOCK_PIPE_TESTS_PASSED")


if __name__ == "__main__":
    main()
