import { performance } from "perf_hooks";
import {
  applyAction,
  createHeadlessGame,
  createPrng,
  getWaitedUsers,
  isGameFinished
} from "./headlessEnv";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import { pickRandomLegalAction } from "./randomLegalBot";

interface GameRunSummary {
  gameIndex: number;
  ok: boolean;
  error?: string;
  steps: number;
  rounds: number;
  winnerHouseId: string | null;
  winnerCastles: number;
  winType: "instant_7_castles" | "round_10_tiebreaker" | "failed";
  leafCounts: Record<string, number>;
}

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

function runSingleGame(
  gameIndex: number,
  playerCount: 3 | 4 | 5 | 6,
  seed: number,
  maxSteps: number
): GameRunSummary {
  const rng = createPrng(seed);
  const leafCounts: Record<string, number> = {};

  try {
    const { entireGame } = createHeadlessGame({
      playerCount,
      gameId: `bench-${gameIndex}`
    });

    let steps = 0;
    let consecutiveNoProgress = 0;

    while (!isGameFinished(entireGame) && steps < maxSteps) {
      const waitedUsers = getWaitedUsers(entireGame);
      if (waitedUsers.length === 0) {
        return {
          gameIndex,
          ok: false,
          error: `No waited users at non-terminal leafState=${entireGame.leafState.constructor.name}`,
          steps,
          rounds: entireGame.ingameGameState?.game.turn ?? 0,
          winnerHouseId: null,
          winnerCastles: 0,
          winType: "failed",
          leafCounts
        };
      }

      const leafBefore = entireGame.leafState;
      const leafName = leafBefore.constructor.name;
      leafCounts[leafName] = (leafCounts[leafName] ?? 0) + 1;

      const user = waitedUsers[Math.floor(rng() * waitedUsers.length)];
      const beforeLeafId = entireGame.leafStateId;
      const msg = pickRandomLegalAction(entireGame, user, rng);

      applyAction(entireGame, user, msg);
      steps += 1;

      // In PlaceOrders / Bidding / ChooseHouseCard multiple players act on same leafStateId;
      // detect genuine deadlocks only if the exact same user stays stuck for too long.
      if (entireGame.leafStateId === beforeLeafId) {
        consecutiveNoProgress += 1;
        if (consecutiveNoProgress > 120) {
          return {
            gameIndex,
            ok: false,
            error: `Potential deadlock at ${leafName} (last msg=${JSON.stringify(msg)})`,
            steps,
            rounds: entireGame.ingameGameState?.game.turn ?? 0,
            winnerHouseId: null,
            winnerCastles: 0,
            winType: "failed",
            leafCounts
          };
        }
      } else {
        consecutiveNoProgress = 0;
      }
    }

    const ingame = entireGame.ingameGameState;
    const leaf = entireGame.leafState;

    if (!(leaf instanceof GameEndedGameState) || !ingame) {
      return {
        gameIndex,
        ok: false,
        error: `Did not reach GameEndedGameState within ${maxSteps} steps (stuck at ${leaf.constructor.name})`,
        steps,
        rounds: ingame?.game.turn ?? 0,
        winnerHouseId: null,
        winnerCastles: 0,
        winType: "failed",
        leafCounts
      };
    }

    const winner = leaf.winner;
    const winnerCastles = ingame.game.getVictoryPoints(winner);
    const winType =
      winnerCastles >= entireGame.gameSettings.victoryPointsCountNeededToWin
        ? "instant_7_castles"
        : "round_10_tiebreaker";

    return {
      gameIndex,
      ok: true,
      steps,
      rounds: ingame.game.turn,
      winnerHouseId: winner.id,
      winnerCastles,
      winType,
      leafCounts
    };
  } catch (err: any) {
    return {
      gameIndex,
      ok: false,
      error: err?.stack || String(err),
      steps: 0,
      rounds: 0,
      winnerHouseId: null,
      winnerCastles: 0,
      winType: "failed",
      leafCounts
    };
  }
}

function main(): void {
  const numGames = parseArg("games", 100);
  const playerCount = parseArg("players", 3) as 3 | 4 | 5 | 6;
  const baseSeed = parseArg("seed", 42);
  const maxSteps = parseArg("max-steps", 4000);

  if (![3, 4, 5, 6].includes(playerCount)) {
    console.error(`Invalid --players ${playerCount}; expected 3, 4, 5, or 6.`);
    process.exit(1);
  }

  console.log(
    `[AGoT Headless Benchmark] Starting ${numGames} games (${playerCount}P Base Game, seed=${baseSeed})...`
  );

  // Warmup 2 games (JIT compile)
  runSingleGame(-1, playerCount, baseSeed + 999991, maxSteps);
  runSingleGame(-2, playerCount, baseSeed + 999992, maxSteps);

  const t0 = performance.now();
  let completed = 0;
  let failed = 0;
  let totalSteps = 0;
  let totalRounds = 0;
  let instantWins = 0;
  let round10Wins = 0;
  const winsByHouse: Record<string, number> = {};
  const globalLeafCounts: Record<string, number> = {};
  const firstErrors: string[] = [];

  for (let i = 0; i < numGames; i++) {
    const res = runSingleGame(i, playerCount, baseSeed + i * 1009, maxSteps);
    totalSteps += res.steps;
    for (const [k, v] of Object.entries(res.leafCounts)) {
      globalLeafCounts[k] = (globalLeafCounts[k] ?? 0) + v;
    }

    if (res.ok && res.winnerHouseId) {
      completed += 1;
      totalRounds += res.rounds;
      winsByHouse[res.winnerHouseId] = (winsByHouse[res.winnerHouseId] ?? 0) + 1;
      if (res.winType === "instant_7_castles") instantWins += 1;
      else round10Wins += 1;
    } else {
      failed += 1;
      if (firstErrors.length < 5) {
        firstErrors.push(`Game #${i}: ${res.error}`);
      }
    }
  }

  const elapsedSec = (performance.now() - t0) / 1000;
  const gamesPerSec = completed / elapsedSec;
  const stepsPerSec = totalSteps / elapsedSec;

  console.log("\n================ BENCHMARK RESULTS ================");
  console.log(`Player Count    : ${playerCount}P (Base Game 2nd Ed + FAQ v2.0)`);
  console.log(`Completed Games : ${completed} / ${numGames} (Failed: ${failed})`);
  console.log(`Elapsed Time    : ${elapsedSec.toFixed(2)} s`);
  console.log(`Throughput      : ${gamesPerSec.toFixed(2)} games/sec | ${stepsPerSec.toFixed(0)} steps/sec (1 CPU core)`);
  if (completed > 0) {
    console.log(`Avg Steps/Game  : ${(totalSteps / completed).toFixed(1)}`);
    console.log(`Avg Rounds/Game : ${(totalRounds / completed).toFixed(2)}`);
    console.log(
      `Victory Types   : 7-Castle Instant = ${instantWins} (${((instantWins / completed) * 100).toFixed(1)}%), R10 Tiebreaker = ${round10Wins} (${((round10Wins / completed) * 100).toFixed(1)}%)`
    );
    console.log("Win Rate by House:");
    for (const [house, count] of Object.entries(winsByHouse).sort((a, b) => b[1] - a[1])) {
      console.log(`  - ${house.padEnd(11)} : ${count} (${((count / completed) * 100).toFixed(1)}%)`);
    }
  }

  console.log("\nExercised Leaf GameStates (top 15):");
  const sortedLeaves = Object.entries(globalLeafCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15);
  for (const [name, count] of sortedLeaves) {
    console.log(`  - ${name.padEnd(40)} : ${count}`);
  }

  if (firstErrors.length > 0) {
    console.log("\nErrors encountered:");
    for (const e of firstErrors) {
      console.log(`  ! ${e}`);
    }
    process.exitCode = 1;
  }
}

main();
