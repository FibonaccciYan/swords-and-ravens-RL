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

import { AgotMicroStepEnv, MicroStepResult } from "./microStepEnv";
import { EncoderVersion, PlayerCount } from "./stateEncoder";

interface WorkerCommand {
  cmd: "info" | "reset" | "step" | "close";
  envIndices?: number[];
  actions?: number[];
  seed?: number;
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

function makeZeroRewards(numEnvs: number, playerCount: number): number[][] {
  return Array.from({ length: numEnvs }, () => new Array<number>(playerCount).fill(0));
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
  const numEnvs = parseIntArg("num-envs", 1);
  const seed = parseIntArg("seed", 42);
  const rawEncoderVersion = parseIntArg("encoder-version", 1);

  if (![3, 4, 5, 6].includes(playerCount)) {
    process.stderr.write(`Invalid --players ${playerCount}; expected 3, 4, 5, or 6.\n`);
    process.exit(1);
  }
  if (numEnvs <= 0) {
    process.stderr.write(`Invalid --num-envs ${numEnvs}; expected >= 1.\n`);
    process.exit(1);
  }
  if (rawEncoderVersion !== 1 && rawEncoderVersion !== 2) {
    process.stderr.write(
      `Invalid --encoder-version ${rawEncoderVersion}; expected 1 or 2.\n`
    );
    process.exit(1);
  }
  const encoderVersion = rawEncoderVersion as EncoderVersion;

  const envs: AgotMicroStepEnv[] = [];
  for (let i = 0; i < numEnvs; i++) {
    envs.push(
      new AgotMicroStepEnv({
        playerCount,
        seed: (seed + i * 1000003) >>> 0,
        encoderVersion
      })
    );
  }

  const meta = envs[0].getMetadata();
  const regionPerEnv = meta.numRegions * meta.regionFeatDim;
  const globalPerEnv = meta.globalFeatDim;
  const maskPerEnv = meta.actionDim;

  const totalRegionFloats = numEnvs * regionPerEnv;
  const totalGlobalFloats = numEnvs * globalPerEnv;
  const totalMaskBytes = numEnvs * maskPerEnv;
  const totalBinaryBytes =
    totalRegionFloats * 4 + totalGlobalFloats * 4 + totalMaskBytes;

  // Allocate from ArrayBuffer directly so Float32Array views are guaranteed 4-byte aligned
  const rawArrayBuffer = new ArrayBuffer(totalBinaryBytes);
  const payloadBuf = Buffer.from(rawArrayBuffer);
  const regionView = new Float32Array(rawArrayBuffer, 0, totalRegionFloats);
  const globalView = new Float32Array(
    rawArrayBuffer,
    totalRegionFloats * 4,
    totalGlobalFloats
  );
  const maskView = new Uint8Array(
    rawArrayBuffer,
    (totalRegionFloats + totalGlobalFloats) * 4,
    totalMaskBytes
  );

  const currentPlayer = new Array<number>(numEnvs).fill(0);
  const rounds = new Array<number>(numEnvs).fill(0);
  const episodeSteps = new Array<number>(numEnvs).fill(0);

  const writeEnvObsToBuffers = (envIdx: number, obs: MicroStepResult): void => {
    regionView.set(obs.regionObs, envIdx * regionPerEnv);
    globalView.set(obs.globalObs, envIdx * globalPerEnv);
    maskView.set(obs.actionMask, envIdx * maskPerEnv);
    currentPlayer[envIdx] = obs.currentPlayer;
  };

  let closing = false;
  let stdinRemainder = "";

  const handleCommand = (cmdObj: WorkerCommand): void => {
    if (cmdObj.cmd === "info") {
      writeJsonFrame({
        playerCount: meta.playerCount,
        encoderVersion: meta.encoderVersion,
        numEnvs,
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
      const indices =
        cmdObj.envIndices && cmdObj.envIndices.length > 0
          ? cmdObj.envIndices
          : Array.from({ length: numEnvs }, (_, i) => i);

      const dones = new Array<number>(numEnvs).fill(0);
      const terminalRewards = makeZeroRewards(numEnvs, playerCount);
      const shapingRewards = makeZeroRewards(numEnvs, playerCount);
      const winners = new Array<number>(numEnvs).fill(-1);

      for (let k = 0; k < indices.length; k++) {
        const i = indices[k];
        if (!Number.isInteger(i) || i < 0 || i >= numEnvs) {
          throw new Error(`Invalid envIndex ${i} in reset (numEnvs=${numEnvs})`);
        }
        const resetSeed =
          cmdObj.seed !== undefined ? (cmdObj.seed + i * 1000003) >>> 0 : undefined;
        const obs = envs[i].reset(resetSeed);
        writeEnvObsToBuffers(i, obs);
        shapingRewards[i] = obs.shapingRewards;
        rounds[i] = obs.rounds;
        episodeSteps[i] = obs.episodeSteps;
      }

      writeJsonFrame(
        {
          currentPlayer: [...currentPlayer],
          dones,
          terminalRewards,
          shapingRewards,
          winners,
          rounds: [...rounds],
          episodeSteps: [...episodeSteps]
        },
        payloadBuf
      );
      return;
    }

    if (cmdObj.cmd === "step") {
      const actions = cmdObj.actions;
      if (!Array.isArray(actions) || actions.length !== numEnvs) {
        throw new Error(
          `step requires actions array of length ${numEnvs}, got ${
            Array.isArray(actions) ? actions.length : typeof actions
          }`
        );
      }

      const dones = new Array<number>(numEnvs).fill(0);
      const terminalRewards = makeZeroRewards(numEnvs, playerCount);
      const shapingRewards = makeZeroRewards(numEnvs, playerCount);
      const winners = new Array<number>(numEnvs).fill(-1);

      for (let i = 0; i < numEnvs; i++) {
        const res = envs[i].step(actions[i]);
        shapingRewards[i] = res.shapingRewards;
        if (res.done) {
          dones[i] = 1;
          terminalRewards[i] = res.terminalRewards;
          winners[i] = res.winner;
          rounds[i] = res.rounds;
          episodeSteps[i] = res.episodeSteps;

          // Auto-reset finished env immediately so returned obs belong to fresh episode
          const fresh = envs[i].reset();
          writeEnvObsToBuffers(i, fresh);
        } else {
          rounds[i] = res.rounds;
          episodeSteps[i] = res.episodeSteps;
          writeEnvObsToBuffers(i, res);
        }
      }

      writeJsonFrame(
        {
          currentPlayer: [...currentPlayer],
          dones,
          terminalRewards,
          shapingRewards,
          winners,
          rounds: [...rounds],
          episodeSteps: [...episodeSteps]
        },
        payloadBuf
      );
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
          const cmdObj = JSON.parse(line) as WorkerCommand;
          handleCommand(cmdObj);
          if (closing) return;
        } catch (err: any) {
          process.stderr.write(`Worker error: ${err?.stack || String(err)}\n`);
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
        const cmdObj = JSON.parse(trimmed) as WorkerCommand;
        handleCommand(cmdObj);
      } catch (err: any) {
        process.stderr.write(`Worker error on EOF: ${err?.stack || String(err)}\n`);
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
