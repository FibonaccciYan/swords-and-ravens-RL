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
import { EncoderVersion, PlayerCount } from "./stateEncoder";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";

interface RecordWorkerCommand {
  cmd: "info" | "reset" | "step" | "export" | "close";
  seed?: number;
  seatNames?: string[];
  action?: number;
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

function writeJsonFrame(obj: unknown, binaryPayload?: Buffer): void {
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

function main(): void {
  const playerCount = parseIntArg("players", 3) as PlayerCount;
  const seed = parseIntArg("seed", 42);
  const rawEncoderVersion = parseIntArg("encoder-version", 1);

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
  const maskBytes = meta.actionDim;
  const totalBinaryBytes = regionFloats * 4 + globalFloats * 4 + maskBytes;

  // Allocate from ArrayBuffer directly so Float32Array views are guaranteed 4-byte aligned
  const rawArrayBuffer = new ArrayBuffer(totalBinaryBytes);
  const payloadBuf = Buffer.from(rawArrayBuffer);
  const regionView = new Float32Array(rawArrayBuffer, 0, regionFloats);
  const globalView = new Float32Array(rawArrayBuffer, regionFloats * 4, globalFloats);
  const maskView = new Uint8Array(
    rawArrayBuffer,
    (regionFloats + globalFloats) * 4,
    maskBytes
  );

  const writeObsToBuffers = (obs: MicroStepResult): void => {
    regionView.set(obs.regionObs, 0);
    globalView.set(obs.globalObs, 0);
    maskView.set(obs.actionMask, 0);
  };

  const getLogCount = (): number => {
    return env.getEntireGame().ingameGameState?.gameLogManager.logs.length ?? 0;
  };

  let closing = false;
  let stdinRemainder = "";

  const handleCommand = (cmdObj: RecordWorkerCommand): void => {
    if (cmdObj.cmd === "info") {
      writeJsonFrame({
        playerCount: meta.playerCount,
        encoderVersion: meta.encoderVersion,
        numEnvs: 1,
        numRegions: meta.numRegions,
        regionFeatDim: meta.regionFeatDim,
        globalFeatDim: meta.globalFeatDim,
        actionDim: meta.actionDim,
        regionIds: meta.regionIds,
        houseIds: meta.houseIds,
        adjacency: meta.adjacency
      });
      return;
    }

    if (cmdObj.cmd === "reset") {
      const resetSeed =
        cmdObj.seed !== undefined ? Number(cmdObj.seed) >>> 0 : undefined;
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

      writeObsToBuffers(obs);
      writeJsonFrame(
        {
          currentPlayer: obs.currentPlayer,
          done: obs.done,
          terminalRewards: obs.terminalRewards,
          winner: obs.winner,
          rounds: obs.rounds,
          episodeSteps: obs.episodeSteps,
          logCount: getLogCount()
        },
        payloadBuf
      );
      return;
    }

    if (cmdObj.cmd === "step") {
      if (typeof cmdObj.action !== "number" || !Number.isInteger(cmdObj.action)) {
        throw new Error(`step requires integer 'action', got ${String(cmdObj.action)}`);
      }
      const res = env.step(cmdObj.action);
      writeObsToBuffers(res);
      writeJsonFrame(
        {
          currentPlayer: res.currentPlayer,
          done: res.done,
          terminalRewards: res.terminalRewards,
          winner: res.winner,
          rounds: res.rounds,
          episodeSteps: res.episodeSteps,
          logCount: getLogCount()
        },
        payloadBuf
      );
      return;
    }

    if (cmdObj.cmd === "export") {
      const entireGame = env.getEntireGame();
      const ingame = entireGame.ingameGameState;
      if (!ingame) {
        throw new Error("Cannot export game outside IngameGameState");
      }

      // Pass null for admin/full view so all logs and states match LocalWebsiteClient saves
      const serializedGame = entireGame.serializeToClient(null);
      const leaf = entireGame.leafState;
      const winnerHouseId =
        leaf instanceof GameEndedGameState ? leaf.winner.id : null;
      const rounds = ingame.game.turn;

      let winType: string = "in_progress";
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

      writeJsonFrame({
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

  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk: string) => {
    if (closing) return;
    stdinRemainder += chunk;

    let nlIdx = stdinRemainder.indexOf("\n");
    while (nlIdx !== -1) {
      const line = stdinRemainder.slice(0, nlIdx).trim();
      stdinRemainder = stdinRemainder.slice(nlIdx + 1);

      if (line.length > 0) {
        try {
          const cmdObj = JSON.parse(line) as RecordWorkerCommand;
          handleCommand(cmdObj);
          if (closing) return;
        } catch (err: any) {
          process.stderr.write(`RecordWorker error: ${err?.stack || String(err)}\n`);
          process.exit(1);
        }
      }
      nlIdx = stdinRemainder.indexOf("\n");
    }
  });

  process.stdin.on("end", () => {
    if (closing) return;
    const trimmed = stdinRemainder.trim();
    if (trimmed.length > 0) {
      try {
        const cmdObj = JSON.parse(trimmed) as RecordWorkerCommand;
        handleCommand(cmdObj);
      } catch (err: any) {
        process.stderr.write(`RecordWorker error on EOF: ${err?.stack || String(err)}\n`);
        process.exit(1);
      }
    }
    if (!closing) {
      rawStdout.write(Buffer.alloc(0), () => {
        process.exit(0);
      });
    }
  });

  process.stdin.resume();
}

main();
