const rawStdout = process.stdout;
console.log = (...args: unknown[]) => {
  process.stderr.write(args.map((a) => String(a)).join(" ") + "\n");
};
console.info = (...args: unknown[]) => {
  process.stderr.write(args.map((a) => String(a)).join(" ") + "\n");
};
console.debug = (...args: unknown[]) => {
  process.stderr.write(args.map((a) => String(a)).join(" ") + "\n");
};
console.warn = (...args: unknown[]) => {
  process.stderr.write(args.map((a) => String(a)).join(" ") + "\n");
};

// Always import microStepEnv first so headlessEnv initializes window timers and EntireGame import order
import { AgotMicroStepEnv, MicroStepResult } from "./microStepEnv";
import { createPrng } from "./headlessEnv";
import {
  LeafEvalInput,
  LeafEvalOutput,
  LookaheadConfig,
  MctsConfig,
  MctsResult,
  runLookaheadSearch,
  runMctsSearch
} from "./mctsEngine";
import { EncoderVersion, PlayerCount } from "./stateEncoder";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";

interface MctsWorkerCommand {
  cmd: "info" | "reset" | "step" | "search_start" | "eval_res" | "export" | "close";
  seed?: number;
  seatNames?: string[];
  action?: number;
  batchSize?: number;
  searchMode?: "puct" | "lookahead";
  sims?: number;
  cPuct?: number;
  maxDepth?: number;
  leafBatch?: number;
  temperature?: number;
  dirichletAlpha?: number;
  dirichletEps?: number;
  fpuReduction?: number;
  topK?: number;
  horizon?: number;
  rolloutsPerAction?: number;
  simRolloutsOnHidden?: number;
  piklTemp?: number;
  rolloutSampleTemp?: number;
  useCrn?: boolean;
  useCombatSolver?: boolean;
}

interface FinalStandingEntry {
  houseId: string;
  userName: string;
  victoryPoints: number;
  controlledLandRegions: number;
  supplyLevel: number;
  powerTokens: number;
  ironThronePos: number;
}

const enum ParseStage {
  HEADER = 0,
  JSON = 1,
  PAYLOAD = 2
}

const MAX_JSON_FRAME_BYTES = 64 * 1024 * 1024;
const EMPTY_BUFFER = Buffer.alloc(0);

function parseIntArg(name: string, defaultValue: number): number {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx !== -1 && idx + 1 < process.argv.length) {
    const parsed = Number(process.argv[idx + 1]);
    if (Number.isInteger(parsed)) {
      return parsed;
    }
  }
  return defaultValue;
}

function writeFrame(obj: unknown, binaryPayload?: Buffer): void {
  const jsonBuf = Buffer.from(JSON.stringify(obj), "utf8");
  const headerBuf = Buffer.allocUnsafe(4);
  headerBuf.writeUInt32LE(jsonBuf.length, 0);

  rawStdout.cork();
  rawStdout.write(headerBuf);
  rawStdout.write(jsonBuf);
  if (binaryPayload && binaryPayload.length > 0) {
    rawStdout.write(binaryPayload);
  }
  rawStdout.uncork();
}

function countLegalActions(actionMask: Uint8Array): number {
  let count = 0;
  for (let i = 0; i < actionMask.length; i++) {
    if (actionMask[i] === 1) {
      count++;
    }
  }
  return count;
}

function main(): void {
  const playerCount = parseIntArg("players", 3) as PlayerCount;
  const seed = parseIntArg("seed", 42);
  const rawEncoderVersion = parseIntArg("encoder-version", 2);

  if (![3, 4, 5, 6].includes(playerCount)) {
    process.stderr.write(`Invalid --players ${playerCount}; expected 3, 4, 5, or 6.\n`);
    process.exit(1);
  }
  if (rawEncoderVersion !== 1 && rawEncoderVersion !== 2) {
    process.stderr.write(
      `Invalid --encoder-version ${rawEncoderVersion}; expected 1 or 2.\n`
    );
    process.exit(1);
  }
  const encoderVersion = rawEncoderVersion as EncoderVersion;

  const env = new AgotMicroStepEnv({
    playerCount,
    seed: seed >>> 0,
    encoderVersion
  });

  const meta = env.getMetadata();
  const regionFloats = meta.numRegions * meta.regionFeatDim;
  const globalFloats = meta.globalFeatDim;
  const actionDim = meta.actionDim;

  // Reusable aligned buffer for single-state responses
  const stateBinaryBytes = regionFloats * 4 + globalFloats * 4 + actionDim;
  const stateArrayBuffer = new ArrayBuffer(stateBinaryBytes);
  const statePayloadBuf = Buffer.from(stateArrayBuffer);
  const stateRegionView = new Float32Array(stateArrayBuffer, 0, regionFloats);
  const stateGlobalView = new Float32Array(
    stateArrayBuffer,
    regionFloats * 4,
    globalFloats
  );
  const stateMaskView = new Uint8Array(
    stateArrayBuffer,
    (regionFloats + globalFloats) * 4,
    actionDim
  );

  // Growable aligned scratch buffer for batched eval_req frames
  let evalArrayBuffer = new ArrayBuffer(Math.max(1, stateBinaryBytes * 8));

  const getLogCount = (): number => {
    return env.getEntireGame().ingameGameState?.gameLogManager.logs.length ?? 0;
  };

  const sendStateFrame = (obs: MicroStepResult): void => {
    stateRegionView.set(obs.regionObs, 0);
    stateGlobalView.set(obs.globalObs, 0);
    stateMaskView.set(obs.actionMask, 0);

    writeFrame(
      {
        type: "state",
        currentPlayer: obs.currentPlayer,
        microPhase: obs.microPhase,
        done: obs.done,
        terminalRewards: obs.terminalRewards,
        winner: obs.winner,
        rounds: obs.rounds,
        episodeSteps: obs.episodeSteps,
        logCount: getLogCount(),
        legalCount: countLegalActions(obs.actionMask)
      },
      statePayloadBuf
    );
  };

  let mctsRng = createPrng((seed ^ 0x9e3779b9) >>> 0);
  let closing = false;
  let pendingEvalResolve: ((outputs: LeafEvalOutput[]) => void) | null = null;
  let pendingEvalBatchSize = 0;

  const evalBatchFn = (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> => {
    const K = reqs.length;
    if (K === 0) {
      return Promise.resolve([]);
    }
    if (pendingEvalResolve !== null) {
      return Promise.reject(new Error("Concurrent evalBatchFn call while eval_res is pending"));
    }

    const regionBytes = K * regionFloats * 4;
    const globalBytes = K * globalFloats * 4;
    const maskBytes = K * actionDim;
    const totalBytes = regionBytes + globalBytes + maskBytes;

    if (evalArrayBuffer.byteLength < totalBytes) {
      evalArrayBuffer = new ArrayBuffer(totalBytes);
    }

    const regionView = new Float32Array(evalArrayBuffer, 0, K * regionFloats);
    const globalView = new Float32Array(evalArrayBuffer, regionBytes, K * globalFloats);
    const maskView = new Uint8Array(evalArrayBuffer, regionBytes + globalBytes, K * actionDim);

    for (let k = 0; k < K; k++) {
      const req = reqs[k];
      regionView.set(req.regionObs, k * regionFloats);
      globalView.set(req.globalObs, k * globalFloats);
      maskView.set(req.actionMask, k * actionDim);
    }

    const payloadView = Buffer.from(evalArrayBuffer, 0, totalBytes);

    return new Promise<LeafEvalOutput[]>((resolve) => {
      pendingEvalBatchSize = K;
      pendingEvalResolve = resolve;
      writeFrame({ type: "eval_req", batchSize: K }, payloadView);
    });
  };

  const handleCommand = async (cmdObj: MctsWorkerCommand): Promise<void> => {
    if (cmdObj.cmd === "info") {
      writeFrame({
        type: "info",
        playerCount: meta.playerCount,
        numRegions: meta.numRegions,
        regionFeatDim: meta.regionFeatDim,
        globalFeatDim: meta.globalFeatDim,
        actionDim: meta.actionDim,
        encoderVersion: meta.encoderVersion,
        regionIds: meta.regionIds,
        houseIds: meta.houseIds,
        adjacency: meta.adjacency
      });
      return;
    }

    if (cmdObj.cmd === "reset") {
      const resetSeed =
        cmdObj.seed !== undefined ? Number(cmdObj.seed) >>> 0 : undefined;
      if (resetSeed !== undefined) {
        mctsRng = createPrng((resetSeed ^ 0x9e3779b9) >>> 0);
      }
      const obs = env.reset(resetSeed);
      const entireGame = env.getEntireGame();

      if (Array.isArray(cmdObj.seatNames) && entireGame.ingameGameState) {
        const ingame = entireGame.ingameGameState;
        for (let houseIdx = 0; houseIdx < meta.houseIds.length; houseIdx++) {
          const rawName = cmdObj.seatNames[houseIdx];
          if (typeof rawName === "string" && rawName.trim().length > 0) {
            const house = ingame.game.houses.get(meta.houseIds[houseIdx]);
            const controller = ingame.safeGetControllerOfHouse(house);
            if (controller) {
              controller.user.name = rawName.trim();
            }
          }
        }
      }

      sendStateFrame(obs);
      return;
    }

    if (cmdObj.cmd === "step") {
      if (typeof cmdObj.action !== "number" || !Number.isInteger(cmdObj.action)) {
        throw new Error(`step requires integer 'action', got ${String(cmdObj.action)}`);
      }
      const res = env.step(cmdObj.action);
      sendStateFrame(res);
      return;
    }

    if (cmdObj.cmd === "search_start") {
      const searchSeed =
        cmdObj.seed !== undefined
          ? Number(cmdObj.seed) >>> 0
          : Math.floor(mctsRng() * 0xffffffff) >>> 0;

      let searchRes: MctsResult;
      if (cmdObj.searchMode === "lookahead") {
        const lookaheadConfig: LookaheadConfig = {
          topK: Number(cmdObj.topK ?? 6),
          horizon: Number(cmdObj.horizon ?? 20),
          rolloutsPerAction: Number(cmdObj.rolloutsPerAction ?? 1),
          simRolloutsOnHidden: Number(cmdObj.simRolloutsOnHidden ?? 2),
          piklTemp: Number(cmdObj.piklTemp ?? 0.08),
          rolloutSampleTemp: Number(cmdObj.rolloutSampleTemp ?? 0.5),
          temperature: Number(cmdObj.temperature ?? 0.0),
          useCrn: cmdObj.useCrn !== undefined ? Boolean(cmdObj.useCrn) : true,
          useCombatSolver:
            cmdObj.useCombatSolver !== undefined ? Boolean(cmdObj.useCombatSolver) : true,
          seed: searchSeed
        };
        searchRes = await runLookaheadSearch(env, lookaheadConfig, evalBatchFn);
      } else {
        const config: MctsConfig = {
          sims: Number(cmdObj.sims ?? 32),
          cPuct: Number(cmdObj.cPuct ?? 1.5),
          maxDepth: Number(cmdObj.maxDepth ?? 24),
          leafBatch: Number(cmdObj.leafBatch ?? 4),
          temperature: Number(cmdObj.temperature ?? 0.0),
          dirichletAlpha: Number(cmdObj.dirichletAlpha ?? 0.0),
          dirichletEps: Number(cmdObj.dirichletEps ?? 0.0),
          fpuReduction: Number(cmdObj.fpuReduction ?? 0.1),
          seed: searchSeed
        };
        searchRes = await runMctsSearch(env, config, evalBatchFn);
      }

      const piBuf = Buffer.from(
        searchRes.piMcts.buffer,
        searchRes.piMcts.byteOffset,
        searchRes.piMcts.byteLength
      );
      writeFrame(
        {
          type: "search_done",
          bestAction: searchRes.bestAction,
          rootQ: searchRes.rootQ,
          totalSims: searchRes.totalSims,
          avgDepth: searchRes.avgDepth,
          elapsedMs: searchRes.elapsedMs
        },
        piBuf
      );
      return;
    }

    if (cmdObj.cmd === "export") {
      const entireGame = env.getEntireGame();
      const ingame = entireGame.ingameGameState;
      if (!ingame) {
        throw new Error("Cannot export game outside IngameGameState");
      }

      const serializedGame = entireGame.serializeToClient(null);
      const leaf = entireGame.leafState;
      const winnerHouseId =
        leaf instanceof GameEndedGameState ? leaf.winner.id : null;
      const rounds = ingame.game.turn;

      let winType = "in_progress";
      if (leaf instanceof GameEndedGameState) {
        winType = ingame.game.areVictoryConditionsFulfilled()
          ? "instant_7_castles"
          : "round_10_tiebreaker";
      }

      const finalStandings: FinalStandingEntry[] = ingame.game
        .getPotentialWinners()
        .filter((h) => !ingame.isVassalHouse(h))
        .map((h) => {
          const controller = ingame.safeGetControllerOfHouse(h);
          const trackIdx = ingame.game.ironThroneTrack.indexOf(h);
          return {
            houseId: h.id,
            userName: controller ? controller.user.name : h.name,
            victoryPoints: ingame.game.getVictoryPoints(h),
            controlledLandRegions: ingame.game.getTotalControlledLandRegions(h),
            supplyLevel: h.supplyLevel,
            powerTokens: h.powerTokens,
            ironThronePos: trackIdx >= 0 ? trackIdx + 1 : -1
          };
        });

      writeFrame({
        type: "export",
        serializedGame,
        finalStandings,
        winnerHouseId,
        rounds,
        winType
      });
      return;
    }

    if (cmdObj.cmd === "close") {
      closing = true;
      rawStdout.write(Buffer.alloc(0), () => {
        process.exit(0);
      });
      return;
    }

    throw new Error(`Unknown command: ${String((cmdObj as { cmd?: unknown }).cmd)}`);
  };

  // Sequential async queue for non-eval_res commands
  const cmdQueue: MctsWorkerCommand[] = [];
  let processingQueue = false;

  const drainQueue = async (): Promise<void> => {
    if (processingQueue) return;
    processingQueue = true;
    try {
      while (cmdQueue.length > 0 && !closing) {
        const nextCmd = cmdQueue.shift()!;
        await handleCommand(nextCmd);
      }
    } catch (err: any) {
      process.stderr.write(`MctsWorker error: ${err?.stack || String(err)}\n`);
      process.exit(1);
    } finally {
      processingQueue = false;
    }
  };

  const handleEvalRes = (cmdObj: MctsWorkerCommand, payload: Buffer): void => {
    if (pendingEvalResolve === null) {
      throw new Error("Received eval_res when no evaluation request is pending");
    }
    const batchSize = Number(cmdObj.batchSize);
    if (batchSize !== pendingEvalBatchSize) {
      throw new Error(
        `eval_res batchSize=${batchSize} does not match pending batchSize=${pendingEvalBatchSize}`
      );
    }

    const expectedBytes = batchSize * (actionDim + playerCount) * 4;
    if (payload.length !== expectedBytes) {
      throw new Error(
        `eval_res payload length=${payload.length}, expected ${expectedBytes}`
      );
    }

    const alignedAb = new ArrayBuffer(expectedBytes);
    new Uint8Array(alignedAb).set(payload);
    const allPriors = new Float32Array(alignedAb, 0, batchSize * actionDim);
    const allValues = new Float32Array(
      alignedAb,
      batchSize * actionDim * 4,
      batchSize * playerCount
    );

    const outputs: LeafEvalOutput[] = new Array(batchSize);
    for (let k = 0; k < batchSize; k++) {
      outputs[k] = {
        priors: allPriors.subarray(k * actionDim, (k + 1) * actionDim),
        values: allValues.subarray(k * playerCount, (k + 1) * playerCount)
      };
    }

    const resolve = pendingEvalResolve;
    pendingEvalResolve = null;
    pendingEvalBatchSize = 0;
    resolve(outputs);
  };

  // Streaming binary-framed stdin parser
  const recvChunks: Buffer[] = [];
  let recvTotalBytes = 0;
  let stage: ParseStage = ParseStage.HEADER;
  let expectedJsonLen = 0;
  let expectedPayloadBytes = 0;
  let pendingCmd: MctsWorkerCommand | null = null;

  const consumeBytes = (n: number): Buffer | null => {
    if (n === 0) return EMPTY_BUFFER;
    if (recvTotalBytes < n) return null;

    const first = recvChunks[0];
    if (first.length === n) {
      recvChunks.shift();
      recvTotalBytes -= n;
      return first;
    }
    if (first.length > n) {
      const slice = first.subarray(0, n);
      recvChunks[0] = first.subarray(n);
      recvTotalBytes -= n;
      return slice;
    }

    const out = Buffer.allocUnsafe(n);
    let offset = 0;
    while (offset < n) {
      const chunk = recvChunks[0];
      const needed = n - offset;
      if (chunk.length <= needed) {
        chunk.copy(out, offset);
        offset += chunk.length;
        recvChunks.shift();
      } else {
        chunk.copy(out, offset, 0, needed);
        recvChunks[0] = chunk.subarray(needed);
        offset += needed;
      }
    }
    recvTotalBytes -= n;
    return out;
  };

  const dispatchFrame = (cmdObj: MctsWorkerCommand, payload: Buffer): void => {
    if (cmdObj.cmd === "eval_res") {
      handleEvalRes(cmdObj, payload);
      return;
    }
    if (cmdObj.cmd === "close") {
      closing = true;
      rawStdout.write(Buffer.alloc(0), () => {
        process.exit(0);
      });
      return;
    }
    cmdQueue.push(cmdObj);
    void drainQueue();
  };

  const processBuffer = (): void => {
    while (!closing) {
      if (stage === ParseStage.HEADER) {
        const hdr = consumeBytes(4);
        if (!hdr) break;
        expectedJsonLen = hdr.readUInt32LE(0);
        if (expectedJsonLen === 0 || expectedJsonLen > MAX_JSON_FRAME_BYTES) {
          throw new Error(`Invalid incoming JSON frame length: ${expectedJsonLen}`);
        }
        stage = ParseStage.JSON;
      }

      if (stage === ParseStage.JSON) {
        const jsonBuf = consumeBytes(expectedJsonLen);
        if (!jsonBuf) break;
        const parsed = JSON.parse(jsonBuf.toString("utf8")) as MctsWorkerCommand;
        pendingCmd = parsed;

        if (parsed.cmd === "eval_res") {
          const batchSize = Number(parsed.batchSize);
          if (!Number.isInteger(batchSize) || batchSize < 0) {
            throw new Error(`Invalid eval_res batchSize: ${String(parsed.batchSize)}`);
          }
          expectedPayloadBytes = batchSize * (actionDim + playerCount) * 4;
        } else {
          expectedPayloadBytes = 0;
        }

        if (expectedPayloadBytes === 0) {
          const cmd = pendingCmd;
          pendingCmd = null;
          stage = ParseStage.HEADER;
          dispatchFrame(cmd, EMPTY_BUFFER);
        } else {
          stage = ParseStage.PAYLOAD;
        }
      }

      if (stage === ParseStage.PAYLOAD) {
        const payload = consumeBytes(expectedPayloadBytes);
        if (!payload) break;
        const cmd = pendingCmd!;
        pendingCmd = null;
        stage = ParseStage.HEADER;
        dispatchFrame(cmd, payload);
      }
    }
  };

  process.stdin.on("data", (chunk: Buffer) => {
    if (closing || chunk.length === 0) return;
    recvChunks.push(chunk);
    recvTotalBytes += chunk.length;
    try {
      processBuffer();
    } catch (err: any) {
      process.stderr.write(`MctsWorker parse error: ${err?.stack || String(err)}\n`);
      process.exit(1);
    }
  });

  process.stdin.on("end", () => {
    if (closing) return;
    if (recvTotalBytes > 0 || stage !== ParseStage.HEADER) {
      process.stderr.write(
        `MctsWorker warning: stdin closed with ${recvTotalBytes} trailing bytes (stage=${stage})\n`
      );
    }
    closing = true;
    rawStdout.write(Buffer.alloc(0), () => {
      process.exit(0);
    });
  });

  process.stdin.resume();
}

main();
