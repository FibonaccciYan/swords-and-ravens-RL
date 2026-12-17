// Always import headlessEnv first
import {
  applyAction,
  createHeadlessGame,
  createPrng,
  getWaitedUsers,
  isGameFinished
} from "./headlessEnv";
import { performance } from "perf_hooks";
import { AgotMicroStepEnv, MicroStepDecisionDriver, MicroStepResult } from "./microStepEnv";
import {
  EncoderVersion,
  getCanonicalSpec,
  getGlobalFeatDim,
  getRegionFeatDim,
  PlayerCount
} from "./stateEncoder";
import { port } from "../src/common/ingame-game-state/game-data-structure/regionTypes";
import {
  footman,
  knight,
  ship,
  siegeEngine
} from "../src/common/ingame-game-state/game-data-structure/unitTypes";

function parseArg(name: string, defaultValue: number): number {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx !== -1 && idx + 1 < process.argv.length) {
    const parsed = Number(process.argv[idx + 1]);
    if (!Number.isNaN(parsed) && parsed > 0) {
      return parsed;
    }
  }
  return defaultValue;
}

function parseEncoderVersionArg(): EncoderVersion {
  const idx = process.argv.indexOf("--encoder-version");
  if (idx === -1) {
    return 1;
  }
  if (idx + 1 >= process.argv.length) {
    console.error("Missing value for --encoder-version; expected 1 or 2.");
    process.exit(1);
  }
  const parsed = Number(process.argv[idx + 1]);
  if (parsed !== 1 && parsed !== 2) {
    console.error(`Invalid --encoder-version ${process.argv[idx + 1]}; expected 1 or 2.`);
    process.exit(1);
  }
  return parsed;
}

function sampleLegalAction(mask: Uint8Array, rng: () => number): number {
  let legalCount = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] === 1) {
      legalCount++;
    } else if (mask[i] !== 0) {
      throw new Error(`Invalid actionMask entry ${mask[i]} at index ${i}`);
    }
  }
  if (legalCount === 0) {
    throw new Error("Encountered empty actionMask on non-terminal step");
  }

  let pick = Math.floor(rng() * legalCount);
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] === 1) {
      if (pick === 0) {
        return i;
      }
      pick--;
    }
  }
  throw new Error("Unreachable: failed to sample legal action");
}

function validateObservation(
  obs: MicroStepResult,
  playerCount: number,
  expectedRegionLen: number,
  expectedGlobalLen: number,
  expectedActionDim: number
): void {
  if (obs.regionObs.length !== expectedRegionLen) {
    throw new Error(
      `regionObs length mismatch: got ${obs.regionObs.length}, expected ${expectedRegionLen}`
    );
  }
  if (obs.globalObs.length !== expectedGlobalLen) {
    throw new Error(
      `globalObs length mismatch: got ${obs.globalObs.length}, expected ${expectedGlobalLen}`
    );
  }
  if (obs.actionMask.length !== expectedActionDim) {
    throw new Error(
      `actionMask length mismatch: got ${obs.actionMask.length}, expected ${expectedActionDim}`
    );
  }

  for (let i = 0; i < obs.regionObs.length; i++) {
    if (!Number.isFinite(obs.regionObs[i])) {
      throw new Error(`Non-finite value in regionObs[${i}]: ${obs.regionObs[i]}`);
    }
  }
  for (let i = 0; i < obs.globalObs.length; i++) {
    if (!Number.isFinite(obs.globalObs[i])) {
      throw new Error(`Non-finite value in globalObs[${i}]: ${obs.globalObs[i]}`);
    }
  }
  if (obs.shapingRewards.length !== playerCount) {
    throw new Error(
      `shapingRewards length=${obs.shapingRewards.length}, expected ${playerCount}`
    );
  }
  for (let i = 0; i < obs.shapingRewards.length; i++) {
    if (!Number.isFinite(obs.shapingRewards[i])) {
      throw new Error(`Non-finite value in shapingRewards[${i}]: ${obs.shapingRewards[i]}`);
    }
  }

  if (obs.done) {
    if (obs.winner < 0 || obs.winner >= playerCount) {
      throw new Error(`Invalid terminal winner=${obs.winner} for ${playerCount}P`);
    }
    if (obs.terminalRewards.length !== playerCount) {
      throw new Error(
        `terminalRewards length=${obs.terminalRewards.length}, expected ${playerCount}`
      );
    }
    if (Math.abs(obs.terminalRewards[obs.winner] - 1.0) > 1e-6) {
      throw new Error(`Expected winner reward 1.0, got ${obs.terminalRewards[obs.winner]}`);
    }
    let rewardSum = 0;
    for (const r of obs.terminalRewards) {
      rewardSum += r;
    }
    if (Math.abs(rewardSum) > 1e-5) {
      throw new Error(`Expected zero-sum terminalRewards, got sum=${rewardSum}`);
    }
  } else {
    if (obs.currentPlayer < 0 || obs.currentPlayer >= playerCount) {
      throw new Error(`Invalid currentPlayer=${obs.currentPlayer}`);
    }
  }
}

function verifyPrefixParity(playerCount: PlayerCount, seed: number): void {
  const spec1 = getCanonicalSpec(playerCount, 1);
  const spec2 = getCanonicalSpec(playerCount, 2);
  const meta1 = spec1.metadata;
  const meta2 = spec2.metadata;

  if (meta1.regionFeatDim !== getRegionFeatDim(playerCount, 1)) {
    throw new Error(`Unexpected v1 regionFeatDim=${meta1.regionFeatDim}`);
  }
  if (meta1.globalFeatDim !== getGlobalFeatDim(playerCount, 1)) {
    throw new Error(`Unexpected v1 globalFeatDim=${meta1.globalFeatDim}`);
  }
  if (meta2.regionFeatDim !== getRegionFeatDim(playerCount, 2)) {
    throw new Error(`Unexpected v2 regionFeatDim=${meta2.regionFeatDim}`);
  }
  if (meta2.globalFeatDim !== getGlobalFeatDim(playerCount, 2)) {
    throw new Error(`Unexpected v2 globalFeatDim=${meta2.globalFeatDim}`);
  }

  const { entireGame } = createHeadlessGame({
    playerCount,
    gameId: `parity-${playerCount}p-${seed}`
  });
  const driver1 = new MicroStepDecisionDriver(playerCount, 1);
  const driver2 = new MicroStepDecisionDriver(playerCount, 2);
  const rng = createPrng(seed ^ 0x517cc1b7);
  let maxRegionDiff = 0;
  let maxGlobalDiff = 0;
  let checkedSteps = 0;

  while (!isGameFinished(entireGame) && checkedSteps < 400) {
    const ingame = entireGame.ingameGameState!;
    const waited = getWaitedUsers(entireGame);
    let chosenUser = waited[0];
    let bestHouseIdx = meta1.houseIds.length;
    for (const u of waited) {
      const hIdx = meta1.houseIds.indexOf(ingame.players.get(u).house.id);
      if (hIdx < bestHouseIdx) {
        bestHouseIdx = hIdx;
        chosenUser = u;
      }
    }

    const d1 = driver1.advanceToDecisionOrMessage(entireGame, chosenUser);
    const d2 = driver2.advanceToDecisionOrMessage(entireGame, chosenUser);

    if (d1.kind !== d2.kind || d1.houseIdx !== d2.houseIdx || d1.microPhase !== d2.microPhase) {
      throw new Error(
        `Driver parity mismatch at step=${checkedSteps}: d1=(${d1.kind},${d1.houseIdx},${d1.microPhase}) vs d2=(${d2.kind},${d2.houseIdx},${d2.microPhase})`
      );
    }

    if (d1.kind === "message-ready") {
      applyAction(entireGame, chosenUser, d1.message);
      continue;
    }
    if (d2.kind !== "need-action") {
      throw new Error("Unreachable: d2 must be need-action");
    }

    for (let r = 0; r < meta1.numRegions; r++) {
      const b1 = r * meta1.regionFeatDim;
      const b2 = r * meta2.regionFeatDim;
      for (let f = 0; f < meta1.regionFeatDim; f++) {
        const diff = Math.abs(d1.regionObs[b1 + f] - d2.regionObs[b2 + f]);
        if (diff > maxRegionDiff) maxRegionDiff = diff;
        if (diff !== 0) {
          throw new Error(
            `Region prefix mismatch at step=${checkedSteps}, region=${meta1.regionIds[r]}, feat=${f}: ` +
              `v1=${d1.regionObs[b1 + f]} vs v2=${d2.regionObs[b2 + f]}`
          );
        }
      }
    }

    for (let g = 0; g < meta1.globalFeatDim; g++) {
      const diff = Math.abs(d1.globalObs[g] - d2.globalObs[g]);
      if (diff > maxGlobalDiff) maxGlobalDiff = diff;
      if (diff !== 0) {
        throw new Error(
          `Global prefix mismatch at step=${checkedSteps}, feat=${g}: ` +
            `v1=${d1.globalObs[g]} vs v2=${d2.globalObs[g]}`
        );
      }
    }

    // Also periodically verify v2 semantic invariants directly against engine helpers
    if (checkedSteps % 25 === 0) {
      const game = ingame.game;
      const world = game.world;
      const actingHouse = d2.house;
      const v1RegDim = meta1.regionFeatDim;
      const v1GlobDim = meta1.globalFeatDim;

      // Ground-truth enemy march reachability via World.getReachableRegions
      const expectedThreatened = new Set<string>();
      for (const r of world.regions.values) {
        if (r.isBlocked) continue;
        const ctrl = r.getController();
        if (!ctrl || ctrl === actingHouse) continue;
        const activeUnits = r.units.values.filter((u) => !u.wounded);
        if (activeUnits.length === 0) continue;
        for (const reachable of world.getReachableRegions(r, ctrl, activeUnits)) {
          if (reachable.type !== port && !reachable.isBlocked) {
            expectedThreatened.add(reachable.id);
          }
        }
      }

      for (let rIdx = 0; rIdx < meta2.numRegions; rIdx++) {
        const rid = meta2.regionIds[rIdx];
        const actualThreat = d2.regionObs[rIdx * meta2.regionFeatDim + v1RegDim];
        const expectedThreat = expectedThreatened.has(rid) ? 1 : 0;
        if (actualThreat !== expectedThreat) {
          throw new Error(
            `isEnemyMarchThreatened mismatch at step=${checkedSteps}, region=${rid}: ` +
              `actual=${actualThreat}, expected=${expectedThreat}`
          );
        }
      }

      // Check roundsRemaining and per-house unit pool & supply headroom
      const expectedRoundsRem = Math.max(0, game.maxTurns - game.turn) / 10;
      if (Math.abs(d2.globalObs[v1GlobDim + 10] - expectedRoundsRem) > 1e-6) {
        throw new Error(
          `roundsRemaining mismatch: got ${d2.globalObs[v1GlobDim + 10]}, expected ${expectedRoundsRem}`
        );
      }
      for (let h = 0; h < playerCount; h++) {
        const house = game.houses.get(meta2.houseIds[h]);
        const hBase = v1GlobDim + 11 + h * 6;
        const expFoot = game.getAvailableUnitsOfType(house, footman) / 10;
        const expKnight = game.getAvailableUnitsOfType(house, knight) / 5;
        const expSiege = game.getAvailableUnitsOfType(house, siegeEngine) / 2;
        const expShip = game.getAvailableUnitsOfType(house, ship) / 6;
        if (
          Math.abs(d2.globalObs[hBase] - expFoot) > 1e-6 ||
          Math.abs(d2.globalObs[hBase + 1] - expKnight) > 1e-6 ||
          Math.abs(d2.globalObs[hBase + 2] - expSiege) > 1e-6 ||
          Math.abs(d2.globalObs[hBase + 3] - expShip) > 1e-6
        ) {
          throw new Error(`Available unit pool mismatch for ${house.id} at step=${checkedSteps}`);
        }
      }
    }

    const act = sampleLegalAction(d1.actionMask, rng);
    const m1 = d1.applyAction(act);
    const m2 = d2.applyAction(act);
    if ((m1 === null) !== (m2 === null)) {
      throw new Error(`applyAction message readiness mismatch at step=${checkedSteps}`);
    }
    if (m1 !== null) {
      applyAction(entireGame, chosenUser, m1);
    }
    checkedSteps++;
  }

  console.log(
    `[Sanity] Prefix parity & v2 semantics verified across ${checkedSteps} steps ` +
      `(v2[:${meta1.regionFeatDim}] vs v1, v2[:${meta1.globalFeatDim}] vs v1): ` +
      `maxRegionDiff=${maxRegionDiff}, maxGlobalDiff=${maxGlobalDiff}`
  );
}

function runSanityChecks(
  playerCount: PlayerCount,
  baseSeed: number,
  encoderVersion: EncoderVersion
): void {
  verifyPrefixParity(playerCount, baseSeed + 99);

  const env = new AgotMicroStepEnv({ playerCount, seed: baseSeed, encoderVersion });
  const meta = env.getMetadata();
  const expectedRegionLen = meta.numRegions * meta.regionFeatDim;
  const obs0 = env.reset(baseSeed);
  validateObservation(obs0, playerCount, expectedRegionLen, meta.globalFeatDim, meta.actionDim);
  if (obs0.shapingRewards.some((v) => v !== 0)) {
    throw new Error(`Expected zero shapingRewards on reset, got [${obs0.shapingRewards.join(", ")}]`);
  }

  // Verify illegal action throws
  let illegalAction = -1;
  for (let i = 0; i < obs0.actionMask.length; i++) {
    if (obs0.actionMask[i] === 0) {
      illegalAction = i;
      break;
    }
  }
  if (illegalAction >= 0) {
    let threw = false;
    try {
      env.step(illegalAction);
    } catch {
      threw = true;
    }
    if (!threw) {
      throw new Error(`Expected env.step(${illegalAction}) to throw on illegal action`);
    }
  }

  // Verify Fog-of-War during PlaceOrdersGameState:
  // Step player 0 through placing orders until currentPlayer changes to player 1,
  // then verify player 1 cannot see player 0's order types (hasHiddenOrder=1, others=0).
  const rng = createPrng(baseSeed + 7);
  let curr = obs0;
  let steps = 0;
  while (!curr.done && curr.currentPlayer === 0 && steps < 30) {
    const act = sampleLegalAction(curr.actionMask, rng);
    curr = env.step(act);
    steps++;
  }
  if (!curr.done && curr.currentPlayer === 1 && curr.rounds === 1) {
    // Dynamic order features start at index: (6 + P) + (P + 1) + 2 + 4 + 4 = 2*P + 17
    const orderOffset = 2 * playerCount + 17;
    let hiddenOrdersFound = 0;
    for (let r = 0; r < meta.numRegions; r++) {
      const base = r * meta.regionFeatDim;
      const hasHidden = curr.regionObs[base + orderOffset];
      if (hasHidden === 1) {
        hiddenOrdersFound++;
        for (let k = 1; k < 8; k++) {
          if (curr.regionObs[base + orderOffset + k] !== 0) {
            throw new Error(
              `Fog-of-War leak at region ${meta.regionIds[r]} offset ${k}: ${curr.regionObs[base + orderOffset + k]}`
            );
          }
        }
      }
    }
    if (hiddenOrdersFound === 0) {
      throw new Error("Expected at least one hidden enemy order during PlaceOrdersGameState");
    }
  }
}

function main(): void {
  const numGames = parseArg("games", 100);
  const playerCount = parseArg("players", 3) as PlayerCount;
  const baseSeed = parseArg("seed", 42);
  const maxSteps = parseArg("max-steps", 15000);
  const encoderVersion = parseEncoderVersionArg();

  if (![3, 4, 5, 6].includes(playerCount)) {
    console.error(`Invalid --players ${playerCount}; expected 3, 4, 5, or 6.`);
    process.exit(1);
  }

  runSanityChecks(playerCount, baseSeed + 12345, encoderVersion);

  const env = new AgotMicroStepEnv({ playerCount, seed: baseSeed, encoderVersion });
  const meta = env.getMetadata();
  const expectedRegionLen = meta.numRegions * meta.regionFeatDim;

  console.log(
    `[AGoT MicroStepEnv Test] Starting ${numGames} games (${playerCount}P Base Game, ` +
      `encoderVersion=v${meta.encoderVersion}, R=${meta.numRegions}, regionFeatDim=${meta.regionFeatDim}, ` +
      `globalFeatDim=${meta.globalFeatDim}, actionDim=${meta.actionDim}, seed=${baseSeed})...`
  );

  // Warmup 2 games
  for (let w = 0; w < 2; w++) {
    const wRng = createPrng(baseSeed + 900000 + w);
    let obs = env.reset(baseSeed + 900000 + w);
    while (!obs.done && obs.episodeSteps < maxSteps) {
      obs = env.step(sampleLegalAction(obs.actionMask, wRng));
    }
  }

  const t0 = performance.now();
  let completed = 0;
  let failed = 0;
  let totalMicroSteps = 0;
  let totalRounds = 0;
  let shapingEvents = 0;
  let cpMusterEvents = 0;
  let crownCpEvents = 0;
  let defenseCastleEvents = 0;
  let totalShapingReward = 0;
  const winsByHouse: Record<string, number> = {};
  const errors: string[] = [];

  const recordShaping = (shapingRewards: number[]): void => {
    for (let i = 0; i < shapingRewards.length; i++) {
      const val = shapingRewards[i];
      if (val === 0) continue;
      shapingEvents++;
      totalShapingReward += val;
      if (Math.abs(val - 1.0) < 1e-6) {
        cpMusterEvents++;
      } else if (Math.abs(val - 0.15) < 1e-6) {
        defenseCastleEvents++;
      } else if (
        Math.abs(val - (0.5 * 2) / 3) < 1e-6 ||
        Math.abs(val - 0.5) < 1e-6
      ) {
        crownCpEvents++;
      }
    }
  };

  for (let g = 0; g < numGames; g++) {
    const gameSeed = baseSeed + g * 1009;
    const actionRng = createPrng(gameSeed ^ 0x9e3779b9);

    try {
      let obs = env.reset(gameSeed);
      validateObservation(
        obs,
        playerCount,
        expectedRegionLen,
        meta.globalFeatDim,
        meta.actionDim
      );
      if (obs.shapingRewards.some((v) => v !== 0)) {
        throw new Error(`Game #${g}: expected zero shapingRewards on reset`);
      }

      while (!obs.done && obs.episodeSteps < maxSteps) {
        const action = sampleLegalAction(obs.actionMask, actionRng);
        obs = env.step(action);
        validateObservation(
          obs,
          playerCount,
          expectedRegionLen,
          meta.globalFeatDim,
          meta.actionDim
        );
        recordShaping(obs.shapingRewards);
      }

      if (!obs.done) {
        failed += 1;
        if (errors.length < 10) {
          errors.push(`Game #${g}: exceeded maxSteps=${maxSteps} (round=${obs.rounds})`);
        }
        continue;
      }

      completed += 1;
      totalMicroSteps += obs.episodeSteps;
      totalRounds += obs.rounds;
      const winHouse = meta.houseIds[obs.winner];
      winsByHouse[winHouse] = (winsByHouse[winHouse] ?? 0) + 1;
    } catch (err: any) {
      failed += 1;
      if (errors.length < 10) {
        errors.push(`Game #${g}: ${err?.stack || String(err)}`);
      }
    }
  }

  const elapsedSec = (performance.now() - t0) / 1000;
  const stepsPerSec = totalMicroSteps / Math.max(elapsedSec, 1e-9);
  const gamesPerSec = completed / Math.max(elapsedSec, 1e-9);

  console.log("\n================ MICRO-STEP TEST RESULTS ================");
  console.log(`Player Count        : ${playerCount}P Base Game (encoderVersion=v${meta.encoderVersion})`);
  console.log(
    `Tensor Dimensions   : regionObs=[${meta.numRegions}, ${meta.regionFeatDim}] (${expectedRegionLen}), ` +
      `globalObs=[${meta.globalFeatDim}], actionDim=${meta.actionDim}`
  );
  console.log(`Completed Games     : ${completed} / ${numGames} (Failed: ${failed})`);
  console.log(`Elapsed Time        : ${elapsedSec.toFixed(2)} s`);
  console.log(
    `Throughput          : ${stepsPerSec.toFixed(0)} micro-steps/sec | ${gamesPerSec.toFixed(2)} games/sec`
  );
  console.log(
    `Shaping Telemetry   : totalEvents=${shapingEvents}, totalSum=${totalShapingReward.toFixed(2)} ` +
      `(CP*Muster=${cpMusterEvents}, CrownCP=${crownCpEvents}, DefenseCastle=${defenseCastleEvents})`
  );
  if (completed > 0) {
    console.log(`Avg Micro-Steps/Game: ${(totalMicroSteps / completed).toFixed(1)}`);
    console.log(`Avg Rounds/Game     : ${(totalRounds / completed).toFixed(2)}`);
    console.log("Win Rate by House:");
    for (const [house, count] of Object.entries(winsByHouse).sort((a, b) => b[1] - a[1])) {
      console.log(`  - ${house.padEnd(11)} : ${count} (${((count / completed) * 100).toFixed(1)}%)`);
    }
  }

  if (errors.length > 0) {
    console.error("\nErrors encountered:");
    for (const e of errors) {
      console.error(`  ! ${e}`);
    }
    process.exitCode = 1;
  }
}

main();
