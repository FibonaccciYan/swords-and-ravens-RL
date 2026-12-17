// Always import microStepEnv first so headlessEnv initializes window timers and EntireGame import order
import { AgotMicroStepEnv, MicroStepResult } from "./microStepEnv";
import { createPrng } from "./headlessEnv";
import { MicroPhase } from "./actionSpace";
import {
  determinizeForHouse,
  LeafEvalInput,
  LeafEvalOutput,
  LookaheadConfig,
  MctsConfig,
  runLookaheadSearch,
  runMctsSearch,
  solvePiklBimatrixEquilibrium
} from "./mctsEngine";
import {
  applyAction,
  createHeadlessGame,
  getWaitedUsers,
  isGameFinished
} from "./headlessEnv";
import EntireGame from "../src/common/EntireGame";
import { MicroStepDecisionDriver } from "./microStepEnv";
import {
  createHttpEvalBatchClient,
  createHttpInferenceClient,
  decideClientMessageForTurn,
  fetchInferenceHealth,
  resolveEncoderVersionFromHealth
} from "./rlWsBot";
import { PlayerCount } from "./stateEncoder";
import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import BiddingGameState from "../src/common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ChooseHouseCardGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import SeeTopWildlingCardGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/see-top-wildling-card-game-state/SeeTopWildlingCardGameState";
import { spawn } from "child_process";
import * as path from "path";
import { performance } from "perf_hooks";

function assert(cond: boolean, msg: string): void {
  if (!cond) {
    throw new Error(`Assertion failed: ${msg}`);
  }
}

function arraysEqualFloat(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function arraysEqualUint8(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function sampleLegalAction(mask: Uint8Array, rng: () => number): number {
  const legal: number[] = [];
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] === 1) legal.push(i);
  }
  assert(legal.length > 0, "Expected >= 1 legal action");
  return legal[Math.floor(rng() * legal.length)];
}

function verifySnapshotParity(env: AgotMicroStepEnv, label: string, seed: number): void {
  const origStep = env.getCurrentStepResult();
  const snap = env.exportFastSnapshot();
  const clone = AgotMicroStepEnv.fromFastSnapshot(snap, {
    playerCount: env.playerCount,
    encoderVersion: env.encoderVersion,
    seed
  });
  const cloneStep = clone.getCurrentStepResult();

  assert(
    cloneStep.currentPlayer === origStep.currentPlayer,
    `${label}: currentPlayer mismatch (${cloneStep.currentPlayer} vs ${origStep.currentPlayer})`
  );
  assert(
    cloneStep.microPhase === origStep.microPhase,
    `${label}: microPhase mismatch (${cloneStep.microPhase} vs ${origStep.microPhase})`
  );
  assert(
    cloneStep.episodeSteps === origStep.episodeSteps,
    `${label}: episodeSteps mismatch (${cloneStep.episodeSteps} vs ${origStep.episodeSteps})`
  );
  assert(
    arraysEqualFloat(cloneStep.regionObs, origStep.regionObs),
    `${label}: regionObs mismatch`
  );
  assert(
    arraysEqualFloat(cloneStep.globalObs, origStep.globalObs),
    `${label}: globalObs mismatch`
  );
  assert(
    arraysEqualUint8(cloneStep.actionMask, origStep.actionMask),
    `${label}: actionMask mismatch`
  );

  // Also test stepping BOTH clone and another clone forward to prove no shared mutation
  const clone2 = AgotMicroStepEnv.fromFastSnapshot(snap, {
    playerCount: env.playerCount,
    encoderVersion: env.encoderVersion,
    seed
  });
  const legal: number[] = [];
  for (let i = 0; i < origStep.actionMask.length; i++) {
    if (origStep.actionMask[i] === 1) legal.push(i);
  }
  const chosenAct = legal[legal.length > 1 ? 1 : 0];
  const next1 = clone.step(chosenAct);
  const next2 = clone2.step(chosenAct);

  assert(
    next1.currentPlayer === next2.currentPlayer &&
      next1.microPhase === next2.microPhase &&
      arraysEqualFloat(next1.regionObs, next2.regionObs) &&
      arraysEqualFloat(next1.globalObs, next2.globalObs) &&
      arraysEqualUint8(next1.actionMask, next2.actionMask),
    `${label}: step parity mismatch between two clones`
  );

  // Ensure original env was not mutated by stepping clone
  const origSnapAfter = env.exportFastSnapshot();
  assert(
    origSnapAfter.gameJson === snap.gameJson,
    `${label}: original EntireGame mutated after stepping clone`
  );
  console.log(`  [PASS] Snapshot clone/restore & step parity: ${label}`);
}

function testSnapshotsAndDeterminization(): void {
  console.log("=== 1. Snapshot Parity & Fog-of-War Determinization Tests ===");
  const env = new AgotMicroStepEnv({
    playerCount: 3,
    encoderVersion: 2,
    seed: 101
  });

  const captured = {
    placeOrders: false,
    placeOrdersDeterminize: false,
    marchAssignUnit: false,
    musterAction: false,
    chooseHouseCard: false,
    chooseHouseCardDeterminize: false,
    bidding: false,
    biddingDeterminize: false,
    seeTopWildling: false
  };

  for (let g = 0; g < 20; g++) {
    const allDone =
      captured.placeOrders &&
      captured.placeOrdersDeterminize &&
      captured.marchAssignUnit &&
      captured.musterAction &&
      captured.chooseHouseCard &&
      captured.chooseHouseCardDeterminize &&
      captured.bidding &&
      captured.biddingDeterminize;
    if (allDone) break;

    const rng = createPrng(5000 + g * 131);
    let stepRes = env.reset(5000 + g * 131);

    let maxIters = 1500;
    while (!stepRes.done && maxIters-- > 0) {
      const eg = env.getEntireGame();
      const leaf = eg.leafState;
      const meta = env.getMetadata();

      // 1. Mid-PlaceOrders (after >= 1 order placed, and specifically when enemy already ready)
      if (leaf instanceof PlaceOrdersGameState) {
        if (!captured.placeOrders && leaf.placedOrders.size >= 1) {
          verifySnapshotParity(env, "mid-PlaceOrders", 777);
          captured.placeOrders = true;
        }
        if (
          !captured.placeOrdersDeterminize &&
          stepRes.currentPlayer === 1 &&
          leaf.readyHouses.length >= 1 &&
          leaf.placedOrders.size >= 2
        ) {
          const rootHouseId = meta.houseIds[1];
          const snap = env.exportFastSnapshot();
          const clone = AgotMicroStepEnv.fromFastSnapshot(snap, {
            playerCount: 3,
            encoderVersion: 2,
            seed: 888,
            skipInitialSync: true
          });
          determinizeForHouse(clone, rootHouseId, createPrng(999));

          const clonedLeaf = clone.getEntireGame().leafState as PlaceOrdersGameState;
          const clonedRootHouse = clone.getEntireGame().ingameGameState!.game.houses.get(rootHouseId);
          assert(
            clonedLeaf.readyHouses.length === 0,
            `PlaceOrders determinize should clear enemy readyHouses, got ${clonedLeaf.readyHouses.length}`
          );
          for (const [r] of clonedLeaf.placedOrders.entries) {
            assert(
              r.getController() === clonedRootHouse,
              `PlaceOrders determinize left enemy order on ${r.id}`
            );
          }
          assert(
            clone.getCurrentStepResult().currentPlayer === 1,
            `PlaceOrders determinize flipped currentPlayer to ${clone.getCurrentStepResult().currentPlayer}`
          );
          console.log("  [PASS] Fog-of-War determinize: PlaceOrdersGameState");
          captured.placeOrdersDeterminize = true;
        }
      }

      // 2. Mid-MARCH_ASSIGN_UNIT (after staging >= 1 unit!)
      if (
        !captured.marchAssignUnit &&
        stepRes.microPhase === MicroPhase.MARCH_ASSIGN_UNIT
      ) {
        const snapBefore = env.exportFastSnapshot();
        if (snapBefore.staging.marchMoves.length >= 1) {
          verifySnapshotParity(env, "mid-MARCH_ASSIGN_UNIT (staged >=1 unit)", 778);
          captured.marchAssignUnit = true;
        }
      }

      // 3. Mid-MUSTER_ACTION (after staging >= 1 mustered unit!)
      if (
        !captured.musterAction &&
        stepRes.microPhase === MicroPhase.MUSTER_ACTION
      ) {
        const snapBefore = env.exportFastSnapshot();
        if (snapBefore.staging.musterMap.length >= 1) {
          verifySnapshotParity(env, "mid-MUSTER_ACTION (staged >=1 unit)", 779);
          captured.musterAction = true;
        }
      }

      // 4. Mid-ChooseHouseCardGameState (when enemy has chosen, root hasn't)
      if (leaf instanceof ChooseHouseCardGameState) {
        if (!captured.chooseHouseCard) {
          verifySnapshotParity(env, "mid-ChooseHouseCardGameState", 780);
          captured.chooseHouseCard = true;
        }
        if (!captured.chooseHouseCardDeterminize && leaf.houseCards.size === 1) {
          const rootHouseId = meta.houseIds[stepRes.currentPlayer];
          const snap = env.exportFastSnapshot();
          const clone = AgotMicroStepEnv.fromFastSnapshot(snap, {
            playerCount: 3,
            encoderVersion: 2,
            seed: 889,
            skipInitialSync: true
          });
          determinizeForHouse(clone, rootHouseId, createPrng(1001));

          const clonedLeaf = clone.getEntireGame().leafState as ChooseHouseCardGameState;
          const clonedRootHouse = clone.getEntireGame().ingameGameState!.game.houses.get(rootHouseId);
          for (const [h, hcd] of clonedLeaf.combatGameState.houseCombatDatas.entries) {
            if (h !== clonedRootHouse) {
              assert(
                hcd.houseCard === null &&
                  hcd.houseCardChosen === false &&
                  !clonedLeaf.houseCards.has(h),
                `ChooseHouseCard determinize failed to clear enemy ${h.id}`
              );
            }
          }
          assert(
            clone.getCurrentStepResult().currentPlayer === stepRes.currentPlayer,
            `ChooseHouseCard determinize flipped currentPlayer`
          );
          console.log("  [PASS] Fog-of-War determinize: ChooseHouseCardGameState");
          captured.chooseHouseCardDeterminize = true;
        }
      }

      // 5. Mid-BiddingGameState (when >= 1 enemy has bid)
      if (leaf instanceof BiddingGameState) {
        if (!captured.bidding) {
          verifySnapshotParity(env, "mid-BiddingGameState", 781);
          captured.bidding = true;
        }
        if (!captured.biddingDeterminize && leaf.bids.size >= 1) {
          const rootHouseId = meta.houseIds[stepRes.currentPlayer];
          const snap = env.exportFastSnapshot();
          const clone = AgotMicroStepEnv.fromFastSnapshot(snap, {
            playerCount: 3,
            encoderVersion: 2,
            seed: 890,
            skipInitialSync: true
          });
          determinizeForHouse(clone, rootHouseId, createPrng(1002));

          const clonedLeaf = clone.getEntireGame().leafState as BiddingGameState<any>;
          const clonedRootHouse = clone.getEntireGame().ingameGameState!.game.houses.get(rootHouseId);
          for (const h of clonedLeaf.bids.keys) {
            assert(
              h === clonedRootHouse,
              `Bidding determinize left enemy bid for ${h.id}`
            );
          }
          assert(
            clone.getCurrentStepResult().currentPlayer === stepRes.currentPlayer,
            `Bidding determinize flipped currentPlayer`
          );
          console.log("  [PASS] Fog-of-War determinize: BiddingGameState");
          captured.biddingDeterminize = true;
        }
      }

      // 6. Optional SeeTopWildlingCard check (index 0 stays fixed)
      if (!captured.seeTopWildling && leaf instanceof SeeTopWildlingCardGameState) {
        const rootHouseId = meta.houseIds[stepRes.currentPlayer];
        const topBefore = leaf.useRavenGameState.game.wildlingDeck[0].id;
        const snap = env.exportFastSnapshot();
        const clone = AgotMicroStepEnv.fromFastSnapshot(snap, {
          playerCount: 3,
          encoderVersion: 2,
          seed: 891,
          skipInitialSync: true
        });
        determinizeForHouse(clone, rootHouseId, createPrng(1003));
        const topAfter = clone.getEntireGame().ingameGameState!.game.wildlingDeck[0].id;
        assert(
          topBefore === topAfter,
          `SeeTopWildlingCard shuffled index 0 (${topBefore} vs ${topAfter})`
        );
        console.log("  [PASS] Fog-of-War determinize: SeeTopWildlingCard keeps index 0 fixed");
        captured.seeTopWildling = true;
      }

      // Bias slightly toward non-skip actions in MARCH_ASSIGN_UNIT / MUSTER_ACTION so staging populates
      let chosen: number;
      if (
        (stepRes.microPhase === MicroPhase.MARCH_ASSIGN_UNIT ||
          stepRes.microPhase === MicroPhase.MUSTER_ACTION) &&
        rng() < 0.85
      ) {
        const skipIdx = env.numRegions + 54;
        const nonSkip: number[] = [];
        for (let i = 0; i < stepRes.actionMask.length; i++) {
          if (stepRes.actionMask[i] === 1 && i !== skipIdx) {
            nonSkip.push(i);
          }
        }
        chosen =
          nonSkip.length > 0
            ? nonSkip[Math.floor(rng() * nonSkip.length)]
            : sampleLegalAction(stepRes.actionMask, rng);
      } else {
        chosen = sampleLegalAction(stepRes.actionMask, rng);
      }
      stepRes = env.step(chosen);
    }
  }

  assert(captured.placeOrders, "Did not reach PlaceOrdersGameState");
  assert(captured.placeOrdersDeterminize, "Did not verify PlaceOrders determinization");
  assert(captured.marchAssignUnit, "Did not reach mid-MARCH_ASSIGN_UNIT with >=1 staged unit");
  assert(captured.musterAction, "Did not reach mid-MUSTER_ACTION with >=1 staged unit");
  assert(captured.chooseHouseCard, "Did not reach ChooseHouseCardGameState");
  assert(captured.chooseHouseCardDeterminize, "Did not verify ChooseHouseCard determinization");
  assert(captured.bidding, "Did not reach BiddingGameState");
  assert(captured.biddingDeterminize, "Did not verify Bidding determinization");

  // Also test Westeros deck shuffle preserves multiset and changes order
  const wEnv = new AgotMicroStepEnv({ playerCount: 3, encoderVersion: 2, seed: 42 });
  wEnv.reset(42);
  const snapW = wEnv.exportFastSnapshot();
  const c1 = AgotMicroStepEnv.fromFastSnapshot(snapW, {
    playerCount: 3,
    encoderVersion: 2,
    seed: 1,
    skipInitialSync: true
  });
  const c2 = AgotMicroStepEnv.fromFastSnapshot(snapW, {
    playerCount: 3,
    encoderVersion: 2,
    seed: 2,
    skipInitialSync: true
  });
  const h0 = wEnv.getMetadata().houseIds[0];
  determinizeForHouse(c1, h0, createPrng(11111));
  determinizeForHouse(c2, h0, createPrng(22222));

  const d1 = c1.getEntireGame().ingameGameState!.game.westerosDecks[0].map((c) => c.id);
  const d2 = c2.getEntireGame().ingameGameState!.game.westerosDecks[0].map((c) => c.id);
  assert(d1.length === d2.length, "Westeros deck length changed");
  assert(
    JSON.stringify([...d1].sort((a, b) => a - b)) ===
      JSON.stringify([...d2].sort((a, b) => a - b)),
    "Westeros deck card multiset changed!"
  );
  assert(
    JSON.stringify(d1) !== JSON.stringify(d2),
    "Westeros deck order did not change across distinct determinization seeds"
  );
  console.log("  [PASS] Westeros & Wildling deck determinization preserves counts & shuffles order");
}

async function testFullGameMcts(): Promise<void> {
  console.log("\n=== 2. Complete 3P Game Run via Max^n PUCT MCTS (sims=16, leafBatch=4, maxDepth=12) ===");
  const env = new AgotMicroStepEnv({
    playerCount: 3,
    encoderVersion: 2,
    seed: 42
  });
  const meta = env.getMetadata();
  const actionDim = meta.actionDim;
  const playerCount = meta.playerCount;

  const dummyUniformEval = async (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> => {
    return reqs.map((req) => {
      const priors = new Float32Array(actionDim);
      let legalCount = 0;
      for (let i = 0; i < actionDim; i++) {
        if (req.actionMask[i] === 1) legalCount++;
      }
      const p = legalCount > 0 ? 1.0 / legalCount : 0;
      for (let i = 0; i < actionDim; i++) {
        if (req.actionMask[i] === 1) priors[i] = p;
      }
      return {
        priors,
        values: new Float32Array(playerCount)
      };
    });
  };

  let stepRes: MicroStepResult = env.reset(42);
  let searchCount = 0;
  let totalSearchMs = 0;
  let totalNonTrivialSearches = 0;

  const t0 = performance.now();
  while (!stepRes.done) {
    const config: MctsConfig = {
      sims: 16,
      cPuct: 1.5,
      maxDepth: 12,
      leafBatch: 4,
      temperature: 0.0,
      dirichletAlpha: 0.3,
      dirichletEps: 0.25,
      fpuReduction: 0.1,
      seed: 10000 + stepRes.episodeSteps
    };

    const res = await runMctsSearch(env, config, dummyUniformEval);
    searchCount++;
    totalSearchMs += res.elapsedMs;
    if (res.totalSims > 0) totalNonTrivialSearches++;

    assert(
      stepRes.actionMask[res.bestAction] === 1,
      `bestAction=${res.bestAction} is illegal at step=${stepRes.episodeSteps}`
    );
    assert(
      res.piMcts.length === actionDim,
      `piMcts length ${res.piMcts.length} !== ${actionDim}`
    );

    let piSum = 0;
    for (let i = 0; i < actionDim; i++) {
      const val = res.piMcts[i];
      assert(Number.isFinite(val) && val >= 0, `Invalid piMcts[${i}]=${val}`);
      if (stepRes.actionMask[i] === 0) {
        assert(val === 0, `Non-zero piMcts on illegal action ${i}: ${val}`);
      }
      piSum += val;
    }
    assert(
      Math.abs(piSum - 1.0) < 1e-4,
      `piMcts sum=${piSum} !== 1.0 at step=${stepRes.episodeSteps}`
    );
    assert(res.rootQ.length === playerCount, `rootQ length=${res.rootQ.length}`);
    for (const q of res.rootQ) {
      assert(Number.isFinite(q), `Non-finite rootQ entry ${q}`);
    }

    stepRes = env.step(res.bestAction);
  }

  const totalSec = (performance.now() - t0) / 1000;
  console.log(
    `  [PASS] 3P MCTS full game completed! winner=${meta.houseIds[stepRes.winner]}, ` +
      `rounds=${stepRes.rounds}, microSteps=${stepRes.episodeSteps}, ` +
      `searches=${searchCount} (${totalNonTrivialSearches} non-trivial), ` +
      `elapsed=${totalSec.toFixed(2)}s, avgSearch=${(totalSearchMs / Math.max(1, totalNonTrivialSearches)).toFixed(2)}ms`
  );

  // Verify deep tree traversal (avgDepth > 1.0), collision handling, and temperature > 0
  const deepEnv = new AgotMicroStepEnv({ playerCount: 3, encoderVersion: 2, seed: 42 });
  const deepStep0 = deepEnv.reset(42);
  const deepRes = await runMctsSearch(
    deepEnv,
    {
      sims: 36,
      cPuct: 1.5,
      maxDepth: 12,
      leafBatch: 4,
      temperature: 1.0,
      dirichletAlpha: 0.3,
      dirichletEps: 0.25,
      fpuReduction: 0.1,
      seed: 7777
    },
    dummyUniformEval
  );
  assert(deepRes.totalSims === 36, `Expected 36 sims, got ${deepRes.totalSims}`);
  assert(
    deepRes.avgDepth > 1.2,
    `Expected multi-level tree descent (avgDepth > 1.2) for sims=36, got ${deepRes.avgDepth}`
  );
  assert(deepStep0.actionMask[deepRes.bestAction] === 1, "deepRes.bestAction must be legal");
  console.log(
    `  [PASS] Multi-depth MCTS (sims=36, leafBatch=4, temp=1.0): avgDepth=${deepRes.avgDepth.toFixed(2)}, elapsed=${deepRes.elapsedMs.toFixed(1)}ms`
  );
}

async function testMctsWorkerStdio(): Promise<void> {
  console.log("\n=== 3. Uniform Binary-Framed mctsWorker.ts Stdio Integration Test ===");
  const workerPath = path.resolve(__dirname, "mctsWorker.ts");
  const child = spawn(
    process.execPath,
    [
      "-r",
      "ts-node/register/transpile-only",
      workerPath,
      "--players",
      "3",
      "--encoder-version",
      "2",
      "--seed",
      "42"
    ],
    {
      stdio: ["pipe", "pipe", "pipe"]
    }
  );

  let stderrBuf = "";
  child.stderr.on("data", (d: Buffer) => {
    stderrBuf += d.toString("utf8");
  });

  // Streaming frame reader on child.stdout
  let stdoutBuf = Buffer.alloc(0);
  const frameQueue: { json: any; payload: Buffer }[] = [];
  let frameWaiter: (() => void) | null = null;

  let metaInfo: any = null;

  const computeExpectedStdoutBytes = (obj: any): number => {
    if (!metaInfo) return 0;
    const R = metaInfo.numRegions;
    const Fr = metaInfo.regionFeatDim;
    const Fg = metaInfo.globalFeatDim;
    const A = metaInfo.actionDim;
    if (obj.type === "state") {
      return R * Fr * 4 + Fg * 4 + A;
    }
    if (obj.type === "eval_req") {
      const K = obj.batchSize;
      return K * (R * Fr * 4 + Fg * 4 + A);
    }
    if (obj.type === "search_done") {
      return A * 4;
    }
    return 0;
  };

  let outStage: "hdr" | "json" | "payload" = "hdr";
  let outJsonLen = 0;
  let outJsonObj: any = null;
  let outPayloadBytes = 0;

  child.stdout.on("data", (chunk: Buffer) => {
    stdoutBuf = Buffer.concat([stdoutBuf, chunk]);
    for (;;) {
      if (outStage === "hdr") {
        if (stdoutBuf.length < 4) break;
        outJsonLen = stdoutBuf.readUInt32LE(0);
        stdoutBuf = stdoutBuf.subarray(4);
        outStage = "json";
      }
      if (outStage === "json") {
        if (stdoutBuf.length < outJsonLen) break;
        const jsonStr = stdoutBuf.subarray(0, outJsonLen).toString("utf8");
        stdoutBuf = stdoutBuf.subarray(outJsonLen);
        outJsonObj = JSON.parse(jsonStr);
        if (outJsonObj.type === "info") {
          metaInfo = outJsonObj;
        }
        outPayloadBytes = computeExpectedStdoutBytes(outJsonObj);
        if (outPayloadBytes === 0) {
          frameQueue.push({ json: outJsonObj, payload: Buffer.alloc(0) });
          outStage = "hdr";
          if (frameWaiter) {
            const w = frameWaiter;
            frameWaiter = null;
            w();
          }
        } else {
          outStage = "payload";
        }
      }
      if (outStage === "payload") {
        if (stdoutBuf.length < outPayloadBytes) break;
        const payload = stdoutBuf.subarray(0, outPayloadBytes);
        stdoutBuf = stdoutBuf.subarray(outPayloadBytes);
        frameQueue.push({ json: outJsonObj, payload });
        outStage = "hdr";
        if (frameWaiter) {
          const w = frameWaiter;
          frameWaiter = null;
          w();
        }
      }
    }
  });

  const nextFrame = async (): Promise<{ json: any; payload: Buffer }> => {
    while (frameQueue.length === 0) {
      await new Promise<void>((resolve) => {
        frameWaiter = resolve;
      });
    }
    return frameQueue.shift()!;
  };

  const buildFrame = (obj: unknown, payload?: Buffer): Buffer => {
    const j = Buffer.from(JSON.stringify(obj), "utf8");
    const h = Buffer.allocUnsafe(4);
    h.writeUInt32LE(j.length, 0);
    return payload && payload.length > 0
      ? Buffer.concat([h, j, payload])
      : Buffer.concat([h, j]);
  };

  // Test coalescing (info + reset in ONE write) AND arbitrary 5-byte chunk splitting!
  const coalesced = Buffer.concat([
    buildFrame({ cmd: "info" }),
    buildFrame({ cmd: "reset", seed: 123, seatNames: ["Alice", "Bob", "Carol"] })
  ]);
  for (let i = 0; i < coalesced.length; i += 5) {
    child.stdin.write(coalesced.subarray(i, Math.min(coalesced.length, i + 5)));
  }

  const infoFrame = await nextFrame();
  assert(infoFrame.json.type === "info", `Expected info frame, got ${infoFrame.json.type}`);
  assert(infoFrame.json.playerCount === 3 && infoFrame.json.encoderVersion === 2, "Bad info dims");

  const resetFrame = await nextFrame();
  assert(resetFrame.json.type === "state", `Expected state frame, got ${resetFrame.json.type}`);
  assert(resetFrame.json.legalCount > 1, "Expected >1 legal actions on reset");

  // Trigger search_start (sims=32 > branching factor so tree descends >1 level & batches vary)
  child.stdin.write(
    buildFrame({
      cmd: "search_start",
      sims: 32,
      cPuct: 1.5,
      maxDepth: 8,
      leafBatch: 4,
      temperature: 0.0,
      dirichletAlpha: 0.0,
      dirichletEps: 0.0,
      fpuReduction: 0.1
    })
  );

  let evalReqCount = 0;
  let searchDoneFrame: { json: any; payload: Buffer };
  for (;;) {
    const f = await nextFrame();
    if (f.json.type === "search_done") {
      searchDoneFrame = f;
      break;
    }
    assert(f.json.type === "eval_req", `Unexpected frame type=${f.json.type}`);
    evalReqCount++;
    const K = f.json.batchSize as number;
    const A = metaInfo.actionDim as number;
    const P = metaInfo.playerCount as number;
    const R = metaInfo.numRegions as number;
    const Fr = metaInfo.regionFeatDim as number;
    const Fg = metaInfo.globalFeatDim as number;

    const maskOffset = K * (R * Fr + Fg) * 4;
    const masks = f.payload.subarray(maskOffset);

    const resAb = new ArrayBuffer(K * (A + P) * 4);
    const priors = new Float32Array(resAb, 0, K * A);
    const values = new Float32Array(resAb, K * A * 4, K * P);
    for (let k = 0; k < K; k++) {
      let legal = 0;
      for (let a = 0; a < A; a++) {
        if (masks[k * A + a] === 1) legal++;
      }
      const p = legal > 0 ? 1.0 / legal : 0;
      for (let a = 0; a < A; a++) {
        if (masks[k * A + a] === 1) priors[k * A + a] = p;
      }
      for (let player = 0; player < P; player++) {
        values[k * P + player] = 0;
      }
    }

    const evalResFrame = buildFrame(
      { cmd: "eval_res", batchSize: K },
      Buffer.from(resAb)
    );
    // Split eval_res across arbitrary chunks too!
    const mid = Math.floor(evalResFrame.length / 2);
    child.stdin.write(evalResFrame.subarray(0, mid));
    child.stdin.write(evalResFrame.subarray(mid));
  }

  assert(evalReqCount >= 5, `Expected >=5 eval_req batches, got ${evalReqCount}`);
  assert(
    searchDoneFrame.json.totalSims === 32,
    `Expected totalSims=32, got ${searchDoneFrame.json.totalSims}`
  );
  assert(
    searchDoneFrame.json.avgDepth > 1.2,
    `Expected worker avgDepth > 1.2 for sims=32, got ${searchDoneFrame.json.avgDepth}`
  );
  const piAb = new ArrayBuffer(searchDoneFrame.payload.length);
  new Uint8Array(piAb).set(searchDoneFrame.payload);
  const piArr = new Float32Array(piAb);
  let piSum = 0;
  for (let i = 0; i < piArr.length; i++) piSum += piArr[i];
  assert(Math.abs(piSum - 1.0) < 1e-4, `Worker piMcts sum=${piSum}`);

  // Step & check lookahead mode in mctsWorker too!
  child.stdin.write(buildFrame({ cmd: "step", action: searchDoneFrame.json.bestAction }));
  const stepFrame = await nextFrame();
  assert(stepFrame.json.type === "state" && stepFrame.json.episodeSteps === 1, "Bad step frame");

  child.stdin.write(
    buildFrame({
      cmd: "search_start",
      searchMode: "lookahead",
      topK: 4,
      horizon: 10,
      rolloutsPerAction: 1,
      simRolloutsOnHidden: 2,
      piklTemp: 0.08,
      rolloutSampleTemp: 0.5,
      temperature: 0.0
    })
  );

  let lookaheadBatches = 0;
  let lookaheadDoneFrame: { json: any; payload: Buffer };
  for (;;) {
    const f = await nextFrame();
    if (f.json.type === "search_done") {
      lookaheadDoneFrame = f;
      break;
    }
    assert(f.json.type === "eval_req", `Unexpected frame type=${f.json.type}`);
    lookaheadBatches++;
    const K = f.json.batchSize as number;
    const A = metaInfo.actionDim as number;
    const P = metaInfo.playerCount as number;
    const R = metaInfo.numRegions as number;
    const Fr = metaInfo.regionFeatDim as number;
    const Fg = metaInfo.globalFeatDim as number;
    const maskOffset = K * (R * Fr + Fg) * 4;
    const masks = f.payload.subarray(maskOffset);

    const resAb = new ArrayBuffer(K * (A + P) * 4);
    const priors = new Float32Array(resAb, 0, K * A);
    const values = new Float32Array(resAb, K * A * 4, K * P);
    for (let k = 0; k < K; k++) {
      let legal = 0;
      for (let a = 0; a < A; a++) {
        if (masks[k * A + a] === 1) legal++;
      }
      const p = legal > 0 ? 1.0 / legal : 0;
      for (let a = 0; a < A; a++) {
        if (masks[k * A + a] === 1) priors[k * A + a] = p;
      }
      for (let player = 0; player < P; player++) {
        values[k * P + player] = 0;
      }
    }
    child.stdin.write(buildFrame({ cmd: "eval_res", batchSize: K }, Buffer.from(resAb)));
  }

  assert(
    lookaheadDoneFrame.json.totalSims === 8,
    `Expected lookahead totalSims=8 (topK=4 * simRolloutsOnHidden=2), got ${lookaheadDoneFrame.json.totalSims}`
  );
  assert(
    lookaheadDoneFrame.json.avgDepth >= 20,
    `Expected PlaceOrders lookahead avgDepth >= 20 (2.0x planning horizon), got ${lookaheadDoneFrame.json.avgDepth}`
  );
  assert(
    lookaheadBatches === 22,
    `Expected 22 eval_req batches (1 root + 20 PlaceOrders rollout + 1 final), got ${lookaheadBatches}`
  );

  child.stdin.write(buildFrame({ cmd: "export" }));
  const exportFrame = await nextFrame();
  assert(
    exportFrame.json.type === "export" &&
      exportFrame.json.serializedGame &&
      Array.isArray(exportFrame.json.finalStandings),
    "Bad export frame"
  );

  child.stdin.write(buildFrame({ cmd: "close" }));
  const exitCode = await new Promise<number | null>((resolve) => {
    child.on("close", resolve);
  });
  assert(exitCode === 0, `mctsWorker exited with code ${exitCode}; stderr=${stderrBuf}`);
  console.log(
    `  [PASS] mctsWorker stdio framing (split+coalesced): puctBatches=${evalReqCount} (avgDepth=${searchDoneFrame.json.avgDepth.toFixed(2)}), ` +
      `lookaheadBatches=${lookaheadBatches} (sims=${lookaheadDoneFrame.json.totalSims}, avgDepth=${lookaheadDoneFrame.json.avgDepth.toFixed(2)}), ` +
      `tensor=(R=${metaInfo.numRegions}, Fr=${metaInfo.regionFeatDim}, Fg=${metaInfo.globalFeatDim}, A=${metaInfo.actionDim})`
  );
}

async function testLookaheadSearch(): Promise<void> {
  console.log("\n=== 4. Cicero-Style Macro-Rollout Lookahead + piKL Search Test ===");
  const env = new AgotMicroStepEnv({ playerCount: 3, encoderVersion: 2, seed: 42 });
  const meta = env.getMetadata();
  const A = meta.actionDim;
  const P = meta.playerCount;
  let stepRes = env.reset(42);

  // Test 1: Simultaneous hidden-info root (PlaceOrdersGameState) uses simRolloutsOnHidden=2
  // and piKL concentrates mass on the candidate branch with higher Critic value
  let batchCall = 0;
  let rootBestCandAction = -1;
  const skewedEval = async (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> => {
    const curCall = batchCall++;
    return reqs.map((req, idx) => {
      const priors = new Float32Array(A);
      const legal: number[] = [];
      for (let a = 0; a < A; a++) {
        if (req.actionMask[a] === 1) legal.push(a);
      }
      // Give descending priors so topK selection is deterministic
      let sum = 0;
      for (let i = 0; i < legal.length; i++) {
        const w = legal.length - i;
        priors[legal[i]] = w;
        sum += w;
      }
      for (let i = 0; i < legal.length; i++) {
        priors[legal[i]] /= sum;
      }
      if (curCall === 0 && idx === 0) {
        // Candidate k=2 (3rd highest prior) will get boosted leaf value +0.8
        rootBestCandAction = legal[2];
      }
      const values = new Float32Array(P);
      // In final leaf eval (or rollout branches), branches 4 and 5 belong to k=2 (M=2)
      if (reqs.length === 12 && (idx === 4 || idx === 5)) {
        values[0] = 0.8;
        values[1] = -0.4;
        values[2] = -0.4;
      }
      return { priors, values };
    });
  };

  const laConfig: LookaheadConfig = {
    topK: 6,
    horizon: 20,
    rolloutsPerAction: 1,
    simRolloutsOnHidden: 2,
    piklTemp: 0.08,
    rolloutSampleTemp: 0.5,
    temperature: 0.0,
    seed: 1234
  };
  const laRes = await runLookaheadSearch(env, laConfig, skewedEval);
  assert(laRes.totalSims === 12, `Expected totalSims=12 (6*2), got ${laRes.totalSims}`);
  assert(
    laRes.avgDepth === 41,
    `Expected PlaceOrders avgDepth=41 (1 + 2.0*20), got ${laRes.avgDepth}`
  );
  let piSum = 0;
  let nonZeroCands = 0;
  const coveredFamilies = new Set<number>();
  for (let a = 0; a < A; a++) {
    piSum += laRes.piMcts[a];
    if (laRes.piMcts[a] > 0) {
      nonZeroCands++;
      if (a < 15) coveredFamilies.add(Math.floor(a / 3));
    }
  }
  assert(Math.abs(piSum - 1.0) < 1e-4, `Lookahead piMcts sum=${piSum}`);
  assert(
    nonZeroCands === 6 && coveredFamilies.size === 5,
    `Expected 6 distinct order candidates covering all 5 families, got cands=${nonZeroCands}, families=${coveredFamilies.size}`
  );
  assert(
    laRes.piMcts[laRes.bestAction] > 0.9,
    `Expected piKL prob > 0.9 on boosted candidate, got ${laRes.piMcts[laRes.bestAction]}`
  );
  console.log(
    `  [PASS] PlaceOrders piKL Lookahead: sims=${laRes.totalSims}, avgDepth=${laRes.avgDepth.toFixed(1)}, ` +
      `families=${coveredFamilies.size}/5, piBest=${laRes.piMcts[laRes.bestAction].toFixed(4)}, ` +
      `rootQ=[${laRes.rootQ.map((v) => v.toFixed(3)).join(", ")}], elapsed=${laRes.elapsedMs.toFixed(1)}ms`
  );

  // Test 2: Advance into Action Phase (non-simultaneous) and verify M=rolloutsPerAction=1 + horizon crossing
  const rng = createPrng(99);
  while (!stepRes.done && env.getEntireGame().leafState instanceof PlaceOrdersGameState) {
    stepRes = env.step(sampleLegalAction(stepRes.actionMask, rng));
  }
  while (!stepRes.done) {
    let legalCount = 0;
    for (let i = 0; i < A; i++) if (stepRes.actionMask[i] === 1) legalCount++;
    if (legalCount > 1) break;
    stepRes = env.step(sampleLegalAction(stepRes.actionMask, rng));
  }
  assert(!stepRes.done, "Expected non-terminal non-PlaceOrders decision");

  const uniformEval = async (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> =>
    reqs.map((req) => {
      const priors = new Float32Array(A);
      let lc = 0;
      for (let a = 0; a < A; a++) if (req.actionMask[a] === 1) lc++;
      const p = lc > 0 ? 1.0 / lc : 0;
      for (let a = 0; a < A; a++) if (req.actionMask[a] === 1) priors[a] = p;
      return { priors, values: new Float32Array(P) };
    });

  const actionRes = await runLookaheadSearch(
    env,
    {
      topK: 6,
      horizon: 20,
      rolloutsPerAction: 1,
      simRolloutsOnHidden: 2,
      piklTemp: 0.08,
      rolloutSampleTemp: 0.5,
      temperature: 0.0,
      seed: 5678
    },
    uniformEval
  );
  let lc = 0;
  for (let i = 0; i < A; i++) if (stepRes.actionMask[i] === 1) lc++;
  const expectedSims = Math.min(6, lc);
  assert(
    actionRes.totalSims === expectedSims,
    `Expected non-simultaneous totalSims=${expectedSims}, got ${actionRes.totalSims}`
  );
  assert(
    actionRes.avgDepth >= 18,
    `Expected deep Action Phase lookahead avgDepth >= 18, got ${actionRes.avgDepth}`
  );
  console.log(
    `  [PASS] Action-Phase Lookahead (M=1): leaf=${env.getEntireGame().leafState.constructor.name}, ` +
      `sims=${actionRes.totalSims}, avgDepth=${actionRes.avgDepth.toFixed(1)}, elapsed=${actionRes.elapsedMs.toFixed(1)}ms`
  );
}

async function testHttpLookaheadSmoke(inferenceUrl: string): Promise<void> {
  console.log(`\n=== CPU-Only HTTP /eval_batch & rlWsBot Lookahead Smoke Test (${inferenceUrl}) ===`);
  let health: Awaited<ReturnType<typeof fetchInferenceHealth>> | null = null;
  for (let i = 0; i < 60; i++) {
    try {
      health = await fetchInferenceHealth(inferenceUrl);
      if (health.ok) break;
    } catch {
      // Wait for server startup
    }
    await new Promise((r) => setTimeout(r, 300));
  }
  assert(Boolean(health?.ok), `Inference server at ${inferenceUrl} did not become healthy`);
  const resolvedHealth = health!;
  const encVer = resolveEncoderVersionFromHealth(resolvedHealth);
  const pCount = resolvedHealth.playerCount as PlayerCount;
  console.log(
    `  Health: device=${resolvedHealth.device}, players=${pCount}, encoder=v${encVer}, actionDim=${resolvedHealth.actionDim}`
  );

  const actFn = createHttpInferenceClient(inferenceUrl);
  const evalBatchFn = createHttpEvalBatchClient(inferenceUrl);
  const { entireGame } = createHeadlessGame({ playerCount: pCount, gameId: "http-smoke-2t" });
  const driver = new MicroStepDecisionDriver(pCount, encVer);

  // 1. Direct POST /eval_batch test (K=3)
  const u0 = getWaitedUsers(entireGame)[0];
  const d0 = driver.advanceToDecisionOrMessage(entireGame, u0);
  assert(d0.kind === "need-action", "Expected need-action on initial state");
  if (d0.kind !== "need-action") return;
  const batchOut = await evalBatchFn([
    { regionObs: d0.regionObs, globalObs: d0.globalObs, actionMask: d0.actionMask },
    { regionObs: d0.regionObs, globalObs: d0.globalObs, actionMask: d0.actionMask },
    { regionObs: d0.regionObs, globalObs: d0.globalObs, actionMask: d0.actionMask }
  ]);
  assert(batchOut.length === 3, `Expected batch length 3, got ${batchOut.length}`);
  for (let b = 0; b < 3; b++) {
    let sum = 0;
    for (let a = 0; a < d0.actionMask.length; a++) {
      if (d0.actionMask[a] === 0) {
        assert(batchOut[b].priors[a] === 0, `Non-zero illegal prior at b=${b}, a=${a}`);
      }
      sum += batchOut[b].priors[a];
    }
    assert(Math.abs(sum - 1.0) < 1e-4, `Batch prior sum=${sum} != 1.0`);
    assert(batchOut[b].values.length === pCount, `Values length mismatch`);
  }
  console.log(`  [PASS] POST /eval_batch K=3: priors sum=1.0, values dim=${pCount}`);

  // 2. Drive 2 turns on client-mirrored EntireGame with Lookahead on key decisions
  let lookaheadPlaceOrders = 0;
  let lookaheadActionPhase = 0;
  let totalMsgs = 0;
  const lookaheadOpts = {
    searchMode: "lookahead" as const,
    topK: 5,
    horizon: 18,
    rolloutsPerAction: 1,
    simRolloutsOnHidden: 2,
    piklTemp: 0.08,
    rolloutSampleTemp: 0.5,
    temperature: 0.0
  };

  while (!isGameFinished(entireGame)) {
    const turn = entireGame.ingameGameState!.game.turn;
    if (turn > 2) break;
    const waited = getWaitedUsers(entireGame);
    if (waited.length === 0) break;
    // Pick last waited user to exercise non-zero seat index during simultaneous PlaceOrders
    const user = waited[waited.length - 1];
    const clientMirror = EntireGame.deserializeFromServer(entireGame.serializeToClient(user));
    const clientUser = clientMirror.users.get(user.id);
    const leafName = clientMirror.leafState.constructor.name;

    let useLa = false;
    if (leafName === "PlaceOrdersGameState" && lookaheadPlaceOrders < 2) {
      useLa = true;
      lookaheadPlaceOrders++;
    } else if (
      (leafName === "ResolveSingleMarchOrderGameState" ||
        leafName === "ChooseHouseCardGameState" ||
        leafName === "BiddingGameState") &&
      lookaheadActionPhase < 3
    ) {
      useLa = true;
      lookaheadActionPhase++;
    }

    const solved = await decideClientMessageForTurn(driver, clientMirror, clientUser, actFn, {
      evalBatchFn: useLa ? evalBatchFn : undefined,
      lookahead: useLa ? lookaheadOpts : { ...lookaheadOpts, searchMode: "raw" },
      seatLabel: user.id
    });
    applyAction(entireGame, user, solved.message);
    totalMsgs++;
  }

  assert(totalMsgs > 0 && lookaheadPlaceOrders >= 1, "Expected >=1 PlaceOrders Lookahead turn");
  console.log(
    `  [PASS] 2-turn client-mirrored rlWsBot Lookahead smoke test: msgs=${totalMsgs}, ` +
      `lookaheadPlaceOrders=${lookaheadPlaceOrders}, lookaheadActionPhase=${lookaheadActionPhase}, ` +
      `endTurn=${entireGame.ingameGameState!.game.turn}`
  );
}

async function testCombatEquilibriumSolver(): Promise<void> {
  console.log("\n=== 5. Cicero 7x7 Combat House-Card piKL-Hedge Equilibrium Test ===");

  // 1. Analytic zero-sum Matching Pennies (uniform prior -> exact 50/50 equilibrium)
  const uMeMp = [Float64Array.from([1, -1]), Float64Array.from([-1, 1])];
  const uOppMp = [Float64Array.from([-1, 1]), Float64Array.from([1, -1])];
  const tau2 = Float64Array.from([0.5, 0.5]);
  const eqMp = solvePiklBimatrixEquilibrium(uMeMp, uOppMp, tau2, tau2, 0.05, 80);
  assert(
    Math.abs(eqMp.piMe[0] - 0.5) < 0.03 && Math.abs(eqMp.piOpp[0] - 0.5) < 0.03,
    `Matching Pennies failed: piMe=[${eqMp.piMe[0].toFixed(3)}, ${eqMp.piMe[1].toFixed(3)}]`
  );

  // 2. Exploitable bluff game: action 0 is strictly dominated unless opponent plays action 1,
  //    but opponent's best response punishes action 0 -> equilibrium shifts to action 1!
  const uMeDom = [Float64Array.from([-0.8, 0.9]), Float64Array.from([0.3, 0.3])];
  const uOppDom = [Float64Array.from([0.8, -0.9]), Float64Array.from([-0.3, -0.3])];
  const eqDom = solvePiklBimatrixEquilibrium(
    uMeDom,
    uOppDom,
    Float64Array.from([0.8, 0.2]),
    Float64Array.from([0.5, 0.5]),
    0.08,
    80
  );
  assert(
    eqDom.piMe[1] > 0.7 && eqDom.piOpp[0] > 0.6,
    `Dominant counterplay failed: piMe=[${eqDom.piMe[0].toFixed(3)}, ${eqDom.piMe[1].toFixed(3)}], piOpp=[${eqDom.piOpp[0].toFixed(3)}, ${eqDom.piOpp[1].toFixed(3)}]`
  );
  console.log(
    `  [PASS] Analytic piKL-Hedge: MP=(${eqMp.piMe[0].toFixed(3)},${eqMp.piMe[1].toFixed(3)}), ` +
      `Counterplay=(me_safe=${eqDom.piMe[1].toFixed(3)}, opp_punish=${eqDom.piOpp[0].toFixed(3)})`
  );

  // 3. Live 3P game advance until ChooseHouseCardGameState with >=2 legal cards
  const env = new AgotMicroStepEnv({ playerCount: 3, encoderVersion: 2, seed: 777 });
  const meta = env.getMetadata();
  const A = meta.actionDim;
  const P = meta.playerCount;
  const rng = createPrng(777);
  let found = false;
  for (let attempt = 0; attempt < 10 && !found; attempt++) {
    let res = env.reset(777 + attempt * 31);
    for (let s = 0; s < 500 && !res.done; s++) {
      if (env.getEntireGame().leafState instanceof ChooseHouseCardGameState) {
        let lc = 0;
        for (let a = 0; a < A; a++) if (res.actionMask[a] === 1) lc++;
        if (lc >= 2) {
          found = true;
          break;
        }
      }
      res = env.step(sampleLegalAction(res.actionMask, rng));
    }
  }
  assert(found, "Failed to reach ChooseHouseCardGameState in 10 attempts");

  const uniformEval = async (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> =>
    reqs.map((req) => {
      const priors = new Float32Array(A);
      let lc = 0;
      for (let a = 0; a < A; a++) if (req.actionMask[a] === 1) lc++;
      const p = lc > 0 ? 1.0 / lc : 0;
      for (let a = 0; a < A; a++) if (req.actionMask[a] === 1) priors[a] = p;
      return { priors, values: new Float32Array(P) };
    });

  const eqRes = await runLookaheadSearch(
    env,
    {
      topK: 6,
      horizon: 10,
      rolloutsPerAction: 1,
      simRolloutsOnHidden: 2,
      piklTemp: 0.12,
      rolloutSampleTemp: 0.5,
      temperature: 0.0,
      useCrn: true,
      useCombatSolver: true,
      seed: 12345
    },
    uniformEval
  );
  let sumPi = 0;
  for (let a = 0; a < A; a++) sumPi += eqRes.piMcts[a];
  assert(Math.abs(sumPi - 1.0) < 1e-4, `Combat eq piMcts sum=${sumPi}`);
  assert(eqRes.totalSims >= 4, `Expected kMe*kOpp >= 4 combat sims, got ${eqRes.totalSims}`);
  console.log(
    `  [PASS] Live ChooseHouseCard 7x7 equilibrium: sims=${eqRes.totalSims} (kMe*kOpp), ` +
      `avgDepth=${eqRes.avgDepth.toFixed(1)}, bestAction=${eqRes.bestAction}, elapsed=${eqRes.elapsedMs.toFixed(1)}ms`
  );
}

async function main(): Promise<void> {
  const smokeIdx = process.argv.indexOf("--http-smoke");
  if (smokeIdx !== -1) {
    const url = process.argv[smokeIdx + 1] || "http://127.0.0.1:5058";
    await testHttpLookaheadSmoke(url);
    return;
  }

  testSnapshotsAndDeterminization();
  await testFullGameMcts();
  await testMctsWorkerStdio();
  await testLookaheadSearch();
  await testCombatEquilibriumSolver();
  console.log("\nALL MCTS ENGINE & WORKER TESTS PASSED!");
}

main().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
