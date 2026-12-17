import { performance } from "perf_hooks";
import {
  applyAction,
  createHeadlessGame,
  createPrng,
  getWaitedUsers,
  isGameFinished
} from "./headlessEnv";
import EntireGame, { SerializedEntireGame } from "../src/common/EntireGame";
import BetterMap from "../src/utils/BetterMap";
import { pickRandomLegalAction } from "./randomLegalBot";

function serializeLogStripped(entireGame: EntireGame): SerializedEntireGame {
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    return entireGame.serializeToClient(null);
  }
  const savedLogs = ingame.gameLogManager.logs;
  const savedLastSeen = ingame.gameLogManager.lastSeenLogTimes;
  ingame.gameLogManager.logs = [];
  ingame.gameLogManager.lastSeenLogTimes = new BetterMap();
  try {
    return entireGame.serializeToClient(null);
  } finally {
    ingame.gameLogManager.logs = savedLogs;
    ingame.gameLogManager.lastSeenLogTimes = savedLastSeen;
  }
}

function deserializeHeadlessClone(
  serialized: SerializedEntireGame | string,
  silenceLogs = true
): EntireGame {
  // Parse from immutable JSON string (or round-trip) to avoid MobX proxy & in-place Combat array mutation
  const freshData: SerializedEntireGame =
    typeof serialized === "string" ? JSON.parse(serialized) : JSON.parse(JSON.stringify(serialized));
  const clone = EntireGame.deserializeFromServer(freshData);
  clone.saveGame = () => {};
  clone.onSaveGame = undefined;
  clone.onSendServerMessage = undefined;
  clone.onWaitedUsers = undefined;
  clone.onReadyToStart = undefined;
  clone.onGameEnded = undefined;
  clone.onNewVoteStarted = undefined;
  clone.onBribeForSupport = undefined;
  clone.onBattleResults = undefined;
  clone.onCaptureSentryMessage = undefined;
  if (silenceLogs && clone.ingameGameState) {
    clone.ingameGameState.log = () => {};
  }
  return clone;
}

function stepRandom(entireGame: EntireGame, rng: () => number): boolean {
  if (isGameFinished(entireGame)) return false;
  const waited = getWaitedUsers(entireGame);
  if (waited.length === 0) return false;
  const u = waited[Math.floor(rng() * waited.length)];
  const msg = pickRandomLegalAction(entireGame, u, rng);
  applyAction(entireGame, u, msg);
  return true;
}

function main(): void {
  const playerCount = 3 as const;
  const rng = createPrng(12345);
  const { entireGame } = createHeadlessGame({ playerCount, gameId: "clone-bench" });

  // Collect snapshots at different rounds and leaf states
  const snapshotsByRound = new Map<number, { round: number; logs: number; full: SerializedEntireGame; stripped: SerializedEntireGame; game: EntireGame }>();
  const capturedLeaves = new Map<string, { leafName: string; round: number; stripped: SerializedEntireGame; origJson: string }>();

  let steps = 0;
  while (!isGameFinished(entireGame) && steps < 3000) {
    const ig = entireGame.ingameGameState!;
    const round = ig.game.turn;
    const leafName = entireGame.leafState.constructor.name;

    if ((round === 1 || round === 5 || round === 9) && !snapshotsByRound.has(round)) {
      const fullSnap = JSON.parse(JSON.stringify(entireGame.serializeToClient(null)));
      const strippedJson = JSON.stringify(serializeLogStripped(entireGame));
      const frozenCopy = deserializeHeadlessClone(fullSnap, false);
      snapshotsByRound.set(round, {
        round,
        logs: ig.gameLogManager.logs.length,
        full: fullSnap,
        stripped: strippedJson as any,
        game: frozenCopy
      });
    }

    if (
      (leafName === "PlaceOrdersGameState" ||
        leafName === "ResolveSingleMarchOrderGameState" ||
        leafName === "ChooseHouseCardGameState" ||
        leafName === "PlayerMusteringGameState" ||
        leafName === "BiddingGameState") &&
      !capturedLeaves.has(leafName)
    ) {
      const stripped = serializeLogStripped(entireGame);
      const origJson = JSON.stringify(stripped);
      capturedLeaves.set(leafName, { leafName, round, stripped, origJson });
    }

    stepRandom(entireGame, rng);
    steps++;
  }

  console.log("=== 1. IMMUTABLE JSON-STRING SNAPSHOT ISOLATION CHECK (ALL KEY PHASES) ===");
  let allSafe = true;
  for (const [leafName, item] of capturedLeaves.entries()) {
    const clone1 = deserializeHeadlessClone(item.origJson, true);
    const beforeClone2Json = JSON.stringify(serializeLogStripped(clone1));
    const simRng = createPrng(999);
    let simSteps = 0;
    while (!isGameFinished(clone1) && simSteps < 25) {
      stepRandom(clone1, simRng);
      simSteps++;
    }
    const clone2 = deserializeHeadlessClone(item.origJson, true);
    const clone2StartJson = JSON.stringify(serializeLogStripped(clone2));
    const exactMatch = clone2StartJson === beforeClone2Json;
    let simSteps2 = 0;
    while (!isGameFinished(clone2) && simSteps2 < 25) {
      stepRandom(clone2, createPrng(777));
      simSteps2++;
    }
    if (!exactMatch) allSafe = false;
    console.log(
      `  [${exactMatch ? "SAFE" : "MISMATCH!"}] ${leafName.padEnd(35)} (R${item.round}) | sim1=${simSteps} steps, sim2=${simSteps2} steps | exactReplayable=${exactMatch}`
    );
  }

  console.log("\n=== 2. SERIALIZE / DESERIALIZE LATENCY BY ROUND (FULL vs LOG-STRIPPED) ===");
  const N_ITER = 300;
  for (const round of [1, 5, 9]) {
    const entry = snapshotsByRound.get(round);
    if (!entry) continue;

    // Warmup
    for (let i = 0; i < 20; i++) {
      deserializeHeadlessClone(entry.stripped, true);
    }

    const tSerFull0 = performance.now();
    for (let i = 0; i < N_ITER; i++) {
      entry.game.serializeToClient(null);
    }
    const serFullMs = (performance.now() - tSerFull0) / N_ITER;

    const tDesFull0 = performance.now();
    for (let i = 0; i < N_ITER; i++) {
      deserializeHeadlessClone(entry.full, true);
    }
    const desFullMs = (performance.now() - tDesFull0) / N_ITER;

    const tSerStrip0 = performance.now();
    for (let i = 0; i < N_ITER; i++) {
      serializeLogStripped(entry.game);
    }
    const serStripMs = (performance.now() - tSerStrip0) / N_ITER;

    const tDesStrip0 = performance.now();
    for (let i = 0; i < N_ITER; i++) {
      deserializeHeadlessClone(entry.stripped, true);
    }
    const desStripMs = (performance.now() - tDesStrip0) / N_ITER;

    const fullJsonKB = (JSON.stringify(entry.full).length / 1024).toFixed(1);
    const stripJsonKB = (JSON.stringify(entry.stripped).length / 1024).toFixed(1);

    console.log(`  Round ${round} (logs=${entry.logs}, full=${fullJsonKB}KB, stripped=${stripJsonKB}KB):`);
    console.log(
      `    Full     : ser=${serFullMs.toFixed(3)}ms + des=${desFullMs.toFixed(3)}ms = ${(serFullMs + desFullMs).toFixed(3)}ms`
    );
    console.log(
      `    Stripped : ser=${serStripMs.toFixed(3)}ms + des=${desStripMs.toFixed(3)}ms = ${(serStripMs + desStripMs).toFixed(3)}ms`
    );
    console.log(
      `    Root-Cached MCTS (1 ser + K des): des-only = ${desStripMs.toFixed(3)}ms/sim (${(1000 / desStripMs).toFixed(0)} clones/sec/core)`
    );
  }

  console.log("\n=== 3. SIMULATED MCTS ROLLOUT BENCHMARK (1-CORE, LOG-STRIPPED + SILENCED LOGS) ===");
  const r5 = snapshotsByRound.get(5) ?? snapshotsByRound.get(1)!;
  const NUM_SEARCHES = 50;
  const SIMS_PER_SEARCH = 32;
  const DEPTH = 6; // 6 engine steps (~10-12 micro-steps lookahead)
  const simRng = createPrng(2026);
  let totalSims = 0;
  let totalSimSteps = 0;

  const tMcts0 = performance.now();
  for (let s = 0; s < NUM_SEARCHES; s++) {
    const rootJson = JSON.stringify(serializeLogStripped(r5.game));
    for (let k = 0; k < SIMS_PER_SEARCH; k++) {
      const simGame = deserializeHeadlessClone(rootJson, true);
      totalSims++;
      for (let d = 0; d < DEPTH; d++) {
        if (!stepRandom(simGame, simRng)) break;
        totalSimSteps++;
      }
    }
  }
  const mctsSec = (performance.now() - tMcts0) / 1000;
  const searchesPerSec1Core = NUM_SEARCHES / mctsSec;
  const simsPerSec1Core = totalSims / mctsSec;
  console.log(
    `  Config : ${NUM_SEARCHES} searches x ${SIMS_PER_SEARCH} sims x depth ${DEPTH} (total ${totalSims} sims, ${totalSimSteps} steps)`
  );
  console.log(
    `  1 Core : ${mctsSec.toFixed(2)}s -> ${searchesPerSec1Core.toFixed(1)} searches/sec (${(1000 / searchesPerSec1Core).toFixed(1)} ms/search) | ${simsPerSec1Core.toFixed(0)} sims/sec`
  );
  console.log(
    `  Est 12-16 Cores (parallel self-play): ~${(searchesPerSec1Core * 10).toFixed(0)} - ${(searchesPerSec1Core * 13).toFixed(0)} searches/sec (~${(simsPerSec1Core * 10).toFixed(0)} - ${(simsPerSec1Core * 13).toFixed(0)} sims/sec)`
  );

  if (!allSafe) {
    console.error("\nWARNING: Snapshot mutation detected! Deep copy of stripped snapshot required before deserialize.");
    process.exitCode = 1;
  }
}

main();
