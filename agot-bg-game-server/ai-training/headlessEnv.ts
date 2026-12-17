// Polyfill browser window timers synchronously before importing EntireGame
// so client-side animation callbacks inside IngameGameState run safely in headless Node.js.
if (typeof (globalThis as any).window === "undefined") {
  (globalThis as any).window = {
    setTimeout: (fn: (...args: any[]) => void, _ms?: number) => {
      try {
        fn();
      } catch {
        // Ignore non-essential UI animation errors in headless mode
      }
      return 0;
    },
    clearTimeout: () => {}
  };
}

import EntireGame from "../src/common/EntireGame";
import User from "../src/server/User";
import BetterMap from "../src/utils/BetterMap";
import { ClientMessage } from "../src/messages/ClientMessage";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import CancelledGameState from "../src/common/cancelled-game-state/CancelledGameState";
import { StoredProfileSettings } from "../src/server/website-client/WebsiteClient";

export interface HeadlessGameOptions {
  playerCount: 3 | 4 | 5 | 6;
  gameId?: string;
  randomHouses?: boolean;
  victoryPointsCountNeededToWin?: number;
}

export interface HeadlessGameInstance {
  entireGame: EntireGame;
  users: User[];
  houseIds: string[];
}

const DEFAULT_PROFILE_SETTINGS: StoredProfileSettings = {
  muted: true,
  houseNamesForChat: false,
  mapScrollbar: false,
  responsiveLayout: false
};

/**
 * Create a pure in-memory headless Swords & Ravens game initialized directly into IngameGameState.
 * Zero WebSocket, zero disk I/O, zero serialization overhead.
 */
export function createHeadlessGame(options: HeadlessGameOptions): HeadlessGameInstance {
  const {
    playerCount,
    gameId = "headless-1",
    randomHouses = false,
    victoryPointsCountNeededToWin = 7
  } = options;

  const entireGame = new EntireGame(gameId, "1", `Headless_${playerCount}P`);

  // Disable debounced saveGame timers and network callbacks for pure in-memory speed
  entireGame.saveGame = () => {};
  entireGame.onSaveGame = undefined;
  entireGame.onSendServerMessage = undefined;
  entireGame.onWaitedUsers = undefined;
  entireGame.onReadyToStart = undefined;
  entireGame.onGameEnded = undefined;
  entireGame.onNewVoteStarted = undefined;
  entireGame.onBribeForSupport = undefined;
  entireGame.onBattleResults = undefined;
  entireGame.onCaptureSentryMessage = undefined;

  // Configure Base Game 2nd Edition settings
  entireGame.gameSettings.setupId = "base-game";
  entireGame.gameSettings.playerCount = playerCount;
  entireGame.gameSettings.pbem = true;
  entireGame.gameSettings.onlyLive = false;
  entireGame.gameSettings.vassals = false;
  entireGame.gameSettings.seaOrderTokens = false;
  entireGame.gameSettings.ironBank = false;
  entireGame.gameSettings.allowGiftingPowerTokens = false;
  entireGame.gameSettings.randomHouses = randomHouses;
  entireGame.gameSettings.victoryPointsCountNeededToWin = victoryPointsCountNeededToWin;

  entireGame.firstStart();

  const houseIds = [...entireGame.selectedGameSetup.houses];
  if (houseIds.length !== playerCount) {
    throw new Error(
      `Expected ${playerCount} houses for base-game setup, got ${houseIds.length}: ${houseIds.join(", ")}`
    );
  }

  const users: User[] = [];
  const houseToUser = new BetterMap<string, User>();
  for (let i = 0; i < playerCount; i++) {
    const userId = String(i + 1);
    const user = entireGame.addUser(userId, `Bot_${userId}`, DEFAULT_PROFILE_SETTINGS);
    // Keep user.connected = false so broadcastCustomToClients skips expensive serializeToClient calls
    users.push(user);
    houseToUser.set(houseIds[i], user);
  }

  entireGame.proceedToIngameGameState(houseIds, houseToUser);

  return {
    entireGame,
    users,
    houseIds
  };
}

export function isGameFinished(entireGame: EntireGame): boolean {
  const leaf = entireGame.leafState;
  return leaf instanceof GameEndedGameState || leaf instanceof CancelledGameState;
}

export function getWaitedUsers(entireGame: EntireGame): User[] {
  if (isGameFinished(entireGame)) {
    return [];
  }
  return entireGame.leafState.getWaitedUsers();
}

export function applyAction(entireGame: EntireGame, user: User, message: ClientMessage): void {
  entireGame.onClientMessage(user, message);
}

/**
 * Simple fast deterministic PRNG (Mulberry32) for reproducible rollouts.
 */
export function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
