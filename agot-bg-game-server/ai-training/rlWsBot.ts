// Always import headlessEnv first so window timers and EntireGame import order are initialized
import "./headlessEnv";

import * as http from "http";
import * as https from "https";
import { URL } from "url";
import WebSocket from "ws";
import BetterMap from "../src/utils/BetterMap";
import EntireGame from "../src/common/EntireGame";
import User from "../src/server/User";
import { ClientMessage } from "../src/messages/ClientMessage";
import { ServerMessage } from "../src/messages/ServerMessage";
import { compress, decompress } from "../src/server/utils/compression";
import GameClient from "../src/client/GameClient";
import LobbyGameState from "../src/common/lobby-game-state/LobbyGameState";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import BiddingGameState from "../src/common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ChooseHouseCardGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import { isGameFinished } from "./headlessEnv";
import { MicroPhase } from "./actionSpace";
import { AgotMicroStepEnv, MicroStepDecisionDriver } from "./microStepEnv";
import {
  EvalBatchFn,
  LeafEvalInput,
  LeafEvalOutput,
  LookaheadConfig,
  runLookaheadSearch
} from "./mctsEngine";
import {
  EncoderVersion,
  getGlobalFeatDim,
  getRegionFeatDim,
  PlayerCount
} from "./stateEncoder";

export interface InferenceResponse {
  action: number;
  values: number[];
  entropy: number;
  latencyMs: number;
}

export interface InferenceHealth {
  ok: boolean;
  device: string;
  checkpoint: string;
  playerCount: number;
  encoderVersion?: EncoderVersion;
  numRegions: number;
  regionFeatDim: number;
  globalFeatDim: number;
  actionDim: number;
  deterministic: boolean;
  temperature: number;
}

export interface InferenceActRequest {
  regionObs: number[];
  globalObs: number[];
  actionMask: number[];
}

export type InferenceActFn = (req: InferenceActRequest) => Promise<InferenceResponse>;

export type BotSearchMode = "raw" | "lookahead";

export interface EvalBatchResponse {
  priors: number[][];
  values: number[][];
  latencyMs: number;
}

export interface BotLookaheadSettings {
  searchMode: BotSearchMode;
  topK: number;
  horizon: number;
  rolloutsPerAction: number;
  simRolloutsOnHidden: number;
  piklTemp: number;
  rolloutSampleTemp: number;
  temperature: number;
}

const LOOKAHEAD_PHASES = new Set<MicroPhase>([
  MicroPhase.PLACE_ORDER,
  MicroPhase.MARCH_PICK_ORIGIN,
  MicroPhase.MARCH_ASSIGN_UNIT,
  MicroPhase.MARCH_LEAVE_PT,
  MicroPhase.CHOOSE_HOUSE_CARD,
  MicroPhase.DECLARE_SUPPORT,
  MicroPhase.USE_VSB,
  MicroPhase.BID,
  MicroPhase.MUSTER_ACTION,
  MicroPhase.CP_CHOOSE_MODE,
  MicroPhase.RAID_PICK_TARGET,
  MicroPhase.RAVEN_MODE,
  MicroPhase.RAVEN_PICK_REGION,
  MicroPhase.RAVEN_PICK_ORDER,
  MicroPhase.SELECT_REGION
]);

const keepAliveHttpAgent = new http.Agent({ keepAlive: true, maxSockets: 16 });
const keepAliveHttpsAgent = new https.Agent({ keepAlive: true, maxSockets: 16 });

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function requestJson<T>(
  method: "GET" | "POST",
  targetUrl: string,
  bodyObj?: unknown,
  timeoutMs = 15000
): Promise<T> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(targetUrl);
    const isHttps = parsed.protocol === "https:";
    const transport = isHttps ? https : http;
    const payload = bodyObj !== undefined ? Buffer.from(JSON.stringify(bodyObj), "utf8") : null;

    const req = transport.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (isHttps ? 443 : 80),
        path: `${parsed.pathname}${parsed.search}`,
        method,
        agent: isHttps ? keepAliveHttpsAgent : keepAliveHttpAgent,
        headers: payload
          ? {
              "Content-Type": "application/json",
              "Content-Length": payload.length
            }
          : undefined,
        timeout: timeoutMs
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          if (!res.statusCode || res.statusCode < 200 || res.statusCode >= 300) {
            reject(
              new Error(`HTTP ${res.statusCode ?? 0} from ${targetUrl}: ${text.slice(0, 400)}`)
            );
            return;
          }
          try {
            resolve(JSON.parse(text) as T);
          } catch (err: any) {
            reject(new Error(`Invalid JSON from ${targetUrl}: ${err?.message ?? err}`));
          }
        });
      }
    );

    req.on("timeout", () => {
      req.destroy(new Error(`Request timeout (${timeoutMs}ms) to ${targetUrl}`));
    });
    req.on("error", reject);

    if (payload) {
      req.write(payload);
    }
    req.end();
  });
}

export async function fetchInferenceHealth(inferenceUrl: string): Promise<InferenceHealth> {
  const base = inferenceUrl.replace(/\/+$/, "");
  return requestJson<InferenceHealth>("GET", `${base}/health`);
}

export function createHttpInferenceClient(inferenceUrl: string): InferenceActFn {
  const base = inferenceUrl.replace(/\/+$/, "");
  const actUrl = `${base}/act`;
  return (payload: InferenceActRequest) => requestJson<InferenceResponse>("POST", actUrl, payload);
}

export function createHttpEvalBatchClient(inferenceUrl: string): EvalBatchFn {
  const base = inferenceUrl.replace(/\/+$/, "");
  const evalBatchUrl = `${base}/eval_batch`;
  return async (reqs: LeafEvalInput[]): Promise<LeafEvalOutput[]> => {
    if (reqs.length === 0) {
      return [];
    }
    const resp = await requestJson<EvalBatchResponse>(
      "POST",
      evalBatchUrl,
      {
        regionObs: reqs.map((r) => Array.from(r.regionObs)),
        globalObs: reqs.map((r) => Array.from(r.globalObs)),
        actionMask: reqs.map((r) => Array.from(r.actionMask))
      },
      30000
    );
    if (!Array.isArray(resp.priors) || resp.priors.length !== reqs.length) {
      throw new Error(
        `eval_batch priors length mismatch: got ${resp.priors?.length}, expected ${reqs.length}`
      );
    }
    if (!Array.isArray(resp.values) || resp.values.length !== reqs.length) {
      throw new Error(
        `eval_batch values length mismatch: got ${resp.values?.length}, expected ${reqs.length}`
      );
    }
    return reqs.map((_, idx) => ({
      priors: Float32Array.from(resp.priors[idx]),
      values: Float32Array.from(resp.values[idx])
    }));
  };
}

/**
 * Drives one full ClientMessage for `user` in `entireGame` by executing micro-steps
 * against the RL inference endpoint (or Cicero Lookahead when enabled) until a complete engine message is assembled.
 */
export async function decideClientMessageForTurn(
  driver: MicroStepDecisionDriver,
  entireGame: EntireGame,
  user: User,
  actFn: InferenceActFn,
  options?: {
    evalBatchFn?: EvalBatchFn;
    lookahead?: BotLookaheadSettings;
    seatLabel?: string;
  }
): Promise<{
  message: ClientMessage;
  houseId: string;
  leafName: string;
  lastInference: InferenceResponse | null;
  microSteps: number;
  totalLatencyMs: number;
}> {
  driver.resetStaging();
  let lastInference: InferenceResponse | null = null;
  let microSteps = 0;
  let totalLatencyMs = 0;
  const MAX_MICRO_STEPS_PER_MESSAGE = 64;
  const seatLabel = options?.seatLabel ?? user.id;

  for (let step = 0; step < MAX_MICRO_STEPS_PER_MESSAGE; step++) {
    const decision = driver.advanceToDecisionOrMessage(entireGame, user);

    if (decision.kind === "message-ready") {
      return {
        message: decision.message,
        houseId: decision.house.id,
        leafName: decision.leafName,
        lastInference,
        microSteps,
        totalLatencyMs
      };
    }

    let legalCount = 0;
    for (let i = 0; i < decision.actionMask.length; i++) {
      if (decision.actionMask[i] === 1) {
        legalCount++;
      }
    }

    let chosenAction: number | null = null;
    if (
      options?.lookahead?.searchMode === "lookahead" &&
      options.evalBatchFn &&
      LOOKAHEAD_PHASES.has(decision.microPhase) &&
      legalCount > 1
    ) {
      const snap = AgotMicroStepEnv.exportSnapshotFromState(entireGame, driver, 0);
      const rootEnv = AgotMicroStepEnv.fromFastSnapshot(snap, {
        playerCount: driver.playerCount,
        encoderVersion: driver.encoderVersion,
        seed: (Date.now() ^ ((step + 1) * 2654435761)) >>> 0,
        preferredHouseIdx: decision.houseIdx
      });
      const rootStep = rootEnv.getCurrentStepResult();
      if (
        !rootStep.done &&
        rootStep.currentPlayer === decision.houseIdx &&
        rootStep.microPhase === decision.microPhase
      ) {
        const laConfig: LookaheadConfig = {
          topK: options.lookahead.topK,
          horizon: options.lookahead.horizon,
          rolloutsPerAction: options.lookahead.rolloutsPerAction,
          simRolloutsOnHidden: options.lookahead.simRolloutsOnHidden,
          piklTemp: options.lookahead.piklTemp,
          rolloutSampleTemp: options.lookahead.rolloutSampleTemp,
          temperature: options.lookahead.temperature,
          seed: (Date.now() ^ ((step + 7) * 2246822519)) >>> 0
        };
        const searchRes = await runLookaheadSearch(rootEnv, laConfig, options.evalBatchFn);
        if (decision.actionMask[searchRes.bestAction] === 1) {
          chosenAction = searchRes.bestAction;
          lastInference = {
            action: chosenAction,
            values: searchRes.rootQ,
            entropy: 0,
            latencyMs: searchRes.elapsedMs
          };
          totalLatencyMs += searchRes.elapsedMs;
          const turn = entireGame.ingameGameState?.game.turn ?? 0;
          console.log(
            `[RL-Lookahead seat=${seatLabel} ${decision.house.id}] Turn ${turn} ${MicroPhase[decision.microPhase]} -> ` +
              `depth=${searchRes.avgDepth.toFixed(1)} | rootQ=[${formatValues(searchRes.rootQ)}] ` +
              `(${searchRes.totalSims} sims, ${searchRes.elapsedMs.toFixed(0)}ms)`
          );
        }
      }
    }

    if (chosenAction === null) {
      const inf = await actFn({
        regionObs: Array.from(decision.regionObs),
        globalObs: Array.from(decision.globalObs),
        actionMask: Array.from(decision.actionMask)
      });
      chosenAction = inf.action;
      lastInference = inf;
      totalLatencyMs += inf.latencyMs ?? 0;
    }

    microSteps += 1;

    const maybeMessage = decision.applyAction(chosenAction);
    if (maybeMessage !== null) {
      return {
        message: maybeMessage,
        houseId: decision.house.id,
        leafName: decision.leafName,
        lastInference,
        microSteps,
        totalLatencyMs
      };
    }
  }

  throw new Error(
    `Exceeded ${MAX_MICRO_STEPS_PER_MESSAGE} micro-steps while assembling message at ${entireGame.leafState.constructor.name}`
  );
}

function formatValues(values: readonly number[]): string {
  return values.map((v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`).join(", ");
}

function formatClientMessageSummary(msg: ClientMessage): string {
  switch (msg.type) {
    case "place-order":
      return `place-order(${msg.regionId} <- #${msg.orderId})`;
    case "ready":
      return "ready";
    case "resolve-march-order": {
      const movesStr = msg.moves
        .map(([r, us]) => `${r}x${us.length}`)
        .join(",");
      return `march(${msg.startingRegionId} -> [${movesStr || "stay"}], pt=${msg.leavePowerToken})`;
    }
    case "resolve-raid":
      return `raid(${msg.orderRegionId} -> ${msg.targetRegionId ?? "skip"})`;
    case "declare-support":
      return `declare-support(${msg.supportedHouseId ?? "none"})`;
    case "choose-house-card":
      return `choose-house-card(${msg.houseCardId})`;
    case "use-valyrian-steel-blade":
      return `use-vsb(${msg.use})`;
    case "resolve-consolidate-power-choice":
      return msg.musterUnits
        ? `cp-muster(${msg.region})`
        : `cp-pt(${msg.region})`;
    case "muster":
      return `muster(${msg.units.map(([r, recs]) => `${r}:${recs.length}`).join(",") || "none"})`;
    case "bid":
      return `bid(${msg.powerTokens} PT)`;
    case "resolve-ties":
      return `resolve-ties(${msg.resolvedTies.map((g) => g.join(">")).join(";")})`;
    case "reconcile-armies":
      return `reconcile(${msg.unitsToRemove.map(([r, u]) => `${r}:-${u.length}`).join(",")})`;
    case "choose-choice":
      return `choose-choice(${msg.choice})`;
    case "select-region":
      return `select-region(${msg.region})`;
    case "select-units":
      return `select-units(${msg.units.map(([r, u]) => `${r}:${u.length}`).join(",") || "0"})`;
    case "select-house-card":
      return `select-house-card(${msg.houseCard})`;
    case "select-orders":
      return `select-orders(${msg.regions.join(",")})`;
    case "replace-order":
      return `raven-replace(${msg.regionId} <- #${msg.orderId})`;
    case "skip-replace-order":
      return "raven-skip";
    case "choose-see-top-wildling-card":
      return "raven-wildling";
    case "choose-top-wildling-card-action":
      return `wildling-card(${msg.action === 0 ? "top" : "bottom"})`;
    default:
      return msg.type;
  }
}

function computeTurnFingerprint(entireGame: EntireGame, user: User): string {
  if (entireGame.childGameState instanceof LobbyGameState) {
    const lobby = entireGame.childGameState;
    const playersStr = lobby.players.entries
      .map(([h, u]) => `${h.id}=${u.id}`)
      .sort()
      .join(",");
    const readyStr = lobby.readyUsers
      ? lobby.readyUsers.map((u) => u.id).sort().join(",")
      : "null";
    return `lobby:${entireGame.leafStateId}:${playersStr}:ready=${readyStr}`;
  }

  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    return `other:${entireGame.leafStateId}`;
  }

  const player = ingame.players.tryGet(user, null);
  const myHouse = player?.house ?? null;
  const leaf = entireGame.leafState;
  let extra = "";

  if (leaf instanceof PlaceOrdersGameState && myHouse) {
    const ownOrders = leaf.placedOrders.entries
      .filter(([r, o]) => r.getController() === myHouse && o !== null)
      .map(([r, o]) => `${r.id}=${o!.id}`)
      .sort()
      .join(",");
    const isReady = leaf.readyHouses.includes(myHouse);
    extra = `:po(${ownOrders}):r=${isReady}`;
  } else if (leaf instanceof BiddingGameState && myHouse) {
    extra = `:bid=${leaf.bids.has(myHouse)}`;
  } else if (leaf instanceof ChooseHouseCardGameState && myHouse) {
    extra = `:hc=${leaf.houseCards.has(myHouse)}`;
  }

  return `ingame:${entireGame.leafStateId}:${leaf.constructor.name}${extra}`;
}

export interface RlWsBotConfig {
  userId: string;
  botIndex: number;
  allAiUserIds: Set<string>;
  gameId: string;
  gameWsUrl: string;
  inferenceAct: InferenceActFn;
  evalBatchFn?: EvalBatchFn;
  lookahead?: BotLookaheadSettings;
  botDelayMs: number;
  encoderVersion?: EncoderVersion;
}

export class RlWebSocketBot {
  private readonly cfg: RlWsBotConfig;
  private readonly encoderVersion: EncoderVersion;
  private socket: WebSocket | null = null;
  private entireGame: EntireGame | null = null;
  private authenticatedUser: User | null = null;
  private driver: MicroStepDecisionDriver | null = null;

  private pingTimer: NodeJS.Timeout | null = null;
  private reconnectTimer: NodeJS.Timeout | null = null;
  private retryTimer: NodeJS.Timeout | null = null;

  private turnLoopRunning = false;
  private pendingRecheck = false;
  private lastSentFingerprint: string | null = null;
  private lastSentAtMs = 0;
  private loggedLobbyWait = false;
  private loggedGameEnded = false;
  private privateChatsInitialized = false;

  constructor(cfg: RlWsBotConfig) {
    this.cfg = cfg;
    this.encoderVersion = cfg.encoderVersion ?? 1;
  }

  start(): void {
    this.connect();
  }

  stop(): void {
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    if (this.pingTimer) clearInterval(this.pingTimer);
    if (this.retryTimer) clearTimeout(this.retryTimer);
    this.socket?.close();
  }

  private connect(): void {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    const ws = new WebSocket(this.cfg.gameWsUrl);
    this.socket = ws;

    ws.on("open", () => {
      console.log(
        `[RL-Bot seat=${this.cfg.userId}] Connected to ${this.cfg.gameWsUrl}, authenticating...`
      );
      this.send({
        type: "authenticate",
        authData: {
          userId: this.cfg.userId,
          requestUserId: this.cfg.userId,
          gameId: this.cfg.gameId,
          authToken: this.cfg.userId
        }
      });

      if (this.pingTimer) clearInterval(this.pingTimer);
      this.pingTimer = setInterval(() => {
        if (this.socket?.readyState === WebSocket.OPEN) {
          this.send({ type: "ping" });
        }
      }, 25000);
    });

    ws.on("message", (data: WebSocket.Data) => {
      this.onRawMessage(data.toString());
    });

    ws.on("close", () => {
      console.log(`[RL-Bot seat=${this.cfg.userId}] Disconnected. Reconnecting in 2s...`);
      this.authenticatedUser = null;
      this.entireGame = null;
      this.driver = null;
      this.lastSentFingerprint = null;
      this.loggedLobbyWait = false;
      this.loggedGameEnded = false;
      this.privateChatsInitialized = false;
      if (this.pingTimer) {
        clearInterval(this.pingTimer);
        this.pingTimer = null;
      }
      if (this.retryTimer) {
        clearTimeout(this.retryTimer);
        this.retryTimer = null;
      }
      this.reconnectTimer = setTimeout(() => this.connect(), 2000);
    });

    ws.on("error", (err) => {
      console.warn(`[RL-Bot seat=${this.cfg.userId}] WS error: ${err.message}`);
    });
  }

  private send(message: ClientMessage): void {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      throw new Error(`Bot ${this.cfg.userId} WebSocket is not open`);
    }
    this.socket.send(compress(JSON.stringify(message)));
  }

  private makeStubGameClient(): GameClient {
    return {
      visibleRegionsSet: null,
      doesControlHouse: (house: any) => {
        if (!house || !this.entireGame?.ingameGameState || !this.authenticatedUser) {
          return false;
        }
        const player = this.entireGame.ingameGameState.players.tryGet(
          this.authenticatedUser,
          null
        );
        if (!player) return false;
        try {
          return this.entireGame.ingameGameState.getControllerOfHouse(house) === player;
        } catch {
          return false;
        }
      }
    } as unknown as GameClient;
  }

  private onRawMessage(raw: string): void {
    let message: ServerMessage;
    try {
      message = JSON.parse(decompress(raw)) as ServerMessage;
    } catch (e) {
      console.error(`[RL-Bot seat=${this.cfg.userId}] Failed to parse server message:`, e);
      return;
    }

    if (message.type === "pong") {
      return;
    }

    if (message.type === "authenticate-response") {
      this.entireGame = EntireGame.deserializeFromServer(message.game);
      this.entireGame.onSendClientMessage = (m: ClientMessage) => this.send(m);
      this.authenticatedUser = this.entireGame.users.get(message.userId);
      this.lastSentFingerprint = null;
      this.loggedLobbyWait = false;
      this.loggedGameEnded = false;

      console.log(
        `[RL-Bot seat=${this.cfg.userId}] Authenticated as ${this.authenticatedUser.name} | state=${this.entireGame.leafState.constructor.name}`
      );
      this.maybeInitPrivateChats();
      this.scheduleTurnCheck();
      return;
    }

    if (!this.entireGame) {
      return;
    }

    if (message.type === "new-private-chat-room") {
      const users = message.users.map((uid) => this.entireGame!.users.get(uid));
      if (!this.entireGame.privateChatRoomsIds.has(users[0])) {
        this.entireGame.privateChatRoomsIds.set(users[0], new BetterMap());
      }
      this.entireGame.privateChatRoomsIds.get(users[0]).set(users[1], message.roomId);
      return;
    }

    if (message.type === "clear-chat-room") {
      return;
    }

    try {
      this.entireGame.onServerMessage(message, this.makeStubGameClient());
    } catch (e) {
      console.error(`[RL-Bot seat=${this.cfg.userId}] Error applying ${message.type}:`, e);
    }

    this.maybeInitPrivateChats();
    this.scheduleTurnCheck();
  }

  private maybeInitPrivateChats(): void {
    if (
      this.privateChatsInitialized ||
      !this.entireGame?.ingameGameState ||
      !this.authenticatedUser
    ) {
      return;
    }
    if (!this.entireGame.ingameGameState.players.has(this.authenticatedUser)) {
      return;
    }
    this.privateChatsInitialized = true;
  }

  private scheduleTurnCheck(): void {
    if (this.turnLoopRunning) {
      this.pendingRecheck = true;
      return;
    }
    void this.runTurnLoop();
  }

  private async runTurnLoop(): Promise<void> {
    this.turnLoopRunning = true;
    try {
      do {
        this.pendingRecheck = false;
        await this.processOnce();
      } while (this.pendingRecheck);
    } catch (err: any) {
      console.error(
        `[RL-Bot seat=${this.cfg.userId}] Turn loop error:`,
        err?.stack || String(err)
      );
    } finally {
      this.turnLoopRunning = false;
    }
  }

  private async processOnce(): Promise<void> {
    const entireGame = this.entireGame;
    const user = this.authenticatedUser;
    if (!entireGame || !user || !this.socket || this.socket.readyState !== WebSocket.OPEN) {
      return;
    }

    // 1. Handle LobbyGameState
    if (entireGame.childGameState instanceof LobbyGameState) {
      await this.handleLobbyState(entireGame, entireGame.childGameState, user);
      return;
    }

    // 2. Handle Terminal GameEndedGameState
    if (isGameFinished(entireGame)) {
      if (!this.loggedGameEnded) {
        this.loggedGameEnded = true;
        const leaf = entireGame.leafState;
        if (leaf instanceof GameEndedGameState) {
          console.log(
            `[RL-Bot seat=${this.cfg.userId}] Game ended! Winner: ${leaf.winner.id}`
          );
        }
      }
      return;
    }

    // 3. Handle IngameGameState
    const ingame = entireGame.ingameGameState;
    if (!ingame || !ingame.players.has(user)) {
      return;
    }

    const waitedUsers = entireGame.leafState.getWaitedUsers();
    if (!waitedUsers.includes(user)) {
      return;
    }

    const fingerprint = computeTurnFingerprint(entireGame, user);
    if (this.isDebounced(fingerprint)) {
      return;
    }

    const pCount = ingame.game.houses.size;
    if (![3, 4, 5, 6].includes(pCount)) {
      console.warn(
        `[RL-Bot seat=${this.cfg.userId}] Unsupported playerCount=${pCount}; expected 3..6.`
      );
      return;
    }
    if (
      !this.driver ||
      this.driver.playerCount !== pCount ||
      this.driver.encoderVersion !== this.encoderVersion
    ) {
      this.driver = new MicroStepDecisionDriver(pCount as PlayerCount, this.encoderVersion);
    }

    if (this.cfg.botDelayMs > 0) {
      await sleep(this.cfg.botDelayMs);
    }

    // Re-check state after delay in case server pushed updates
    if (
      this.entireGame !== entireGame ||
      this.authenticatedUser !== user ||
      !this.socket ||
      this.socket.readyState !== WebSocket.OPEN ||
      isGameFinished(entireGame)
    ) {
      return;
    }
    if (!entireGame.leafState.getWaitedUsers().includes(user)) {
      return;
    }
    const afterDelayFingerprint = computeTurnFingerprint(entireGame, user);
    if (afterDelayFingerprint !== fingerprint || this.isDebounced(afterDelayFingerprint)) {
      this.pendingRecheck = true;
      return;
    }

    const solved = await decideClientMessageForTurn(
      this.driver,
      entireGame,
      user,
      this.cfg.inferenceAct,
      {
        evalBatchFn: this.cfg.evalBatchFn,
        lookahead: this.cfg.lookahead,
        seatLabel: this.cfg.userId
      }
    );

    // Final safety check before sending over WS
    if (
      this.entireGame !== entireGame ||
      this.authenticatedUser !== user ||
      !this.socket ||
      this.socket.readyState !== WebSocket.OPEN ||
      isGameFinished(entireGame) ||
      !entireGame.leafState.getWaitedUsers().includes(user)
    ) {
      return;
    }
    const finalFingerprint = computeTurnFingerprint(entireGame, user);
    if (finalFingerprint !== fingerprint) {
      this.pendingRecheck = true;
      return;
    }

    this.markSent(finalFingerprint);
    this.send(solved.message);

    const valStr = solved.lastInference
      ? `values=[${formatValues(solved.lastInference.values)}]`
      : "values=[auto]";
    const latStr = solved.lastInference
      ? `${solved.totalLatencyMs.toFixed(1)}ms`
      : "0ms";

    console.log(
      `[RL-Bot seat=${this.cfg.userId} ${solved.houseId}] Turn ${ingame.game.turn} ${solved.leafName} -> ${formatClientMessageSummary(
        solved.message
      )} | ${valStr} (${solved.microSteps} step(s), ${latStr})`
    );
  }

  private async handleLobbyState(
    entireGame: EntireGame,
    lobby: LobbyGameState,
    user: User
  ): Promise<void> {
    const myEntry = lobby.players.entries.find(([, u]) => u === user);

    // Ready Check active
    if (lobby.readyUsers !== null) {
      if (myEntry && !lobby.readyUsers.includes(user)) {
        const fp = computeTurnFingerprint(entireGame, user);
        if (this.isDebounced(fp)) return;
        await sleep(Math.min(this.cfg.botDelayMs, 150));
        if (
          this.entireGame === entireGame &&
          lobby.readyUsers !== null &&
          !lobby.readyUsers.includes(user)
        ) {
          this.markSent(fp);
          this.send({ type: "ready" });
          console.log(`[RL-Bot seat=${this.cfg.userId}] Ready Check confirmed.`);
        }
      }
      return;
    }

    // House selection
    if (!myEntry) {
      const availableHouses = lobby.getAvailableHouses();
      const takenHouses = new Set(lobby.players.keys.map((h) => h.id));
      const freeHouses = availableHouses.filter((h) => !takenHouses.has(h.id));
      if (freeHouses.length === 0) {
        return;
      }

      const humanHasChosen = lobby.players.values.some(
        (u) => !this.cfg.allAiUserIds.has(u.id)
      );
      if (!lobby.settings.randomHouses && !humanHasChosen) {
        if (!this.loggedLobbyWait) {
          this.loggedLobbyWait = true;
          console.log(
            `[RL-Bot seat=${this.cfg.userId}] In lobby; waiting for human seat to pick a house first...`
          );
        }
        return;
      }

      const fp = computeTurnFingerprint(entireGame, user);
      if (this.isDebounced(fp)) return;

      const pickIdx = Math.min(this.cfg.botIndex, freeHouses.length - 1);
      const chosen = freeHouses[pickIdx];
      await sleep(Math.min(this.cfg.botDelayMs, 200));

      // Re-verify still unseated and house still free
      if (
        this.entireGame !== entireGame ||
        lobby.readyUsers !== null ||
        lobby.players.entries.some(([, u]) => u === user) ||
        lobby.players.keys.some((h) => h.id === chosen.id)
      ) {
        this.pendingRecheck = true;
        return;
      }

      this.markSent(fp);
      this.send({
        type: "choose-house",
        house: chosen.id,
        password: lobby.password ?? ""
      });
      console.log(`[RL-Bot seat=${this.cfg.userId}] Claimed house ${chosen.id} in lobby.`);
    }
  }

  private isDebounced(fingerprint: string): boolean {
    if (this.lastSentFingerprint !== fingerprint) {
      return false;
    }
    return Date.now() - this.lastSentAtMs < 5000;
  }

  private markSent(fingerprint: string): void {
    this.lastSentFingerprint = fingerprint;
    this.lastSentAtMs = Date.now();
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
    }
    this.retryTimer = setTimeout(() => {
      if (this.lastSentFingerprint === fingerprint) {
        this.lastSentFingerprint = null;
        this.scheduleTurnCheck();
      }
    }, 5500);
  }
}

async function waitForInferenceReady(inferenceUrl: string, timeoutMs = 45000): Promise<InferenceHealth> {
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown = null;
  while (Date.now() < deadline) {
    try {
      const health = await fetchInferenceHealth(inferenceUrl);
      if (health.ok) {
        return health;
      }
    } catch (err) {
      lastError = err;
    }
    await sleep(500);
  }
  throw new Error(
    `Inference server at ${inferenceUrl} did not become healthy within ${timeoutMs}ms: ${
      (lastError as Error)?.message ?? lastError
    }`
  );
}

function parseOptionalEncoderVersionArg(): EncoderVersion | undefined {
  const idx = process.argv.indexOf("--encoder-version");
  if (idx === -1) {
    return undefined;
  }
  if (idx + 1 >= process.argv.length) {
    throw new Error("Missing value after --encoder-version (expected 1 or 2).");
  }
  const parsed = Number(process.argv[idx + 1]);
  if (parsed !== 1 && parsed !== 2) {
    throw new Error(`Invalid --encoder-version ${process.argv[idx + 1]}; expected 1 or 2.`);
  }
  return parsed;
}

export function resolveEncoderVersionFromHealth(
  health: InferenceHealth,
  cliOverride?: EncoderVersion
): EncoderVersion {
  if (![3, 4, 5, 6].includes(health.playerCount)) {
    throw new Error(
      `Unsupported playerCount=${health.playerCount} from inference /health; expected 3..6.`
    );
  }
  const p = health.playerCount as PlayerCount;
  let detected: EncoderVersion;

  if (health.encoderVersion !== undefined) {
    if (health.encoderVersion !== 1 && health.encoderVersion !== 2) {
      throw new Error(
        `Invalid encoderVersion=${String(health.encoderVersion)} from inference /health; expected 1 or 2.`
      );
    }
    const expReg = getRegionFeatDim(p, health.encoderVersion);
    const expGlob = getGlobalFeatDim(p, health.encoderVersion);
    if (health.regionFeatDim !== expReg || health.globalFeatDim !== expGlob) {
      throw new Error(
        `Inference /health dims (${health.regionFeatDim}, ${health.globalFeatDim}) do not match ` +
          `declared encoderVersion=${health.encoderVersion} (${expReg}, ${expGlob}) for ${p}P.`
      );
    }
    detected = health.encoderVersion;
  } else if (
    health.regionFeatDim === getRegionFeatDim(p, 2) &&
    health.globalFeatDim === getGlobalFeatDim(p, 2)
  ) {
    detected = 2;
  } else if (
    health.regionFeatDim === getRegionFeatDim(p, 1) &&
    health.globalFeatDim === getGlobalFeatDim(p, 1)
  ) {
    detected = 1;
  } else {
    throw new Error(
      `Inference /health dims (regionFeatDim=${health.regionFeatDim}, globalFeatDim=${health.globalFeatDim}) ` +
        `do not match encoder v1 (${getRegionFeatDim(p, 1)}, ${getGlobalFeatDim(p, 1)}) or ` +
        `v2 (${getRegionFeatDim(p, 2)}, ${getGlobalFeatDim(p, 2)}) for ${p}P.`
    );
  }

  if (cliOverride !== undefined && cliOverride !== detected) {
    throw new Error(
      `CLI --encoder-version ${cliOverride} conflicts with inference /health encoderVersion=${detected}.`
    );
  }
  return detected;
}

async function main(): Promise<void> {
  const cliEncoderVersion = parseOptionalEncoderVersionArg();
  const gameWsUrl = process.env.GAME_WS_URL || "ws://127.0.0.1:5000";
  const inferenceUrl = process.env.RL_INFERENCE_URL || "http://127.0.0.1:5055";
  const gameId = process.env.GAME_ID || "1";
  const botDelayMs = Math.max(0, Number(process.env.BOT_DELAY_MS ?? "300") || 0);
  const aiUserIds = (process.env.AI_USER_IDS || "2,3")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  if (aiUserIds.length === 0) {
    throw new Error("AI_USER_IDS must contain at least one seat userId (e.g. '2,3').");
  }

  console.log(`[RL-Bot] Waiting for inference server at ${inferenceUrl}...`);
  const health = await waitForInferenceReady(inferenceUrl);
  const encoderVersion = resolveEncoderVersionFromHealth(health, cliEncoderVersion);
  console.log(
    `[RL-Bot] Inference ready: players=${health.playerCount}, encoderVersion=v${encoderVersion}, ` +
      `regionFeatDim=${health.regionFeatDim}, globalFeatDim=${health.globalFeatDim}, actionDim=${health.actionDim}, ` +
      `device=${health.device}, deterministic=${health.deterministic}, ckpt=${health.checkpoint}`
  );
  console.log(
    `[RL-Bot] Connecting seats [${aiUserIds.join(", ")}] to ${gameWsUrl} (gameId=${gameId}, delay=${botDelayMs}ms)`
  );

  const actFn = createHttpInferenceClient(inferenceUrl);
  const rawSearchMode = (process.env.BOT_SEARCH_MODE || "raw").trim().toLowerCase();
  const searchMode: BotSearchMode = rawSearchMode === "lookahead" ? "lookahead" : "raw";
  const parseEnvNum = (name: string, fallback: number): number => {
    const raw = process.env[name];
    if (raw === undefined || raw.trim() === "") return fallback;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  const lookaheadSettings: BotLookaheadSettings = {
    searchMode,
    topK: Math.max(1, Math.floor(parseEnvNum("BOT_TOP_K", 6))),
    horizon: Math.max(0, Math.floor(parseEnvNum("BOT_HORIZON", 18))),
    rolloutsPerAction: Math.max(1, Math.floor(parseEnvNum("BOT_ROLLOUTS_PER_ACTION", 1))),
    simRolloutsOnHidden: Math.max(1, Math.floor(parseEnvNum("BOT_SIM_ROLLOUTS", 2))),
    piklTemp: Math.max(0, parseEnvNum("BOT_PIKL_TEMP", 0.12)),
    rolloutSampleTemp: Math.max(0, parseEnvNum("BOT_ROLLOUT_SAMPLE_TEMP", 0.5)),
    temperature: Math.max(0, parseEnvNum("BOT_LOOKAHEAD_TEMP", 0.0))
  };
  const evalBatchFn =
    searchMode === "lookahead" ? createHttpEvalBatchClient(inferenceUrl) : undefined;
  console.log(
    searchMode === "lookahead"
      ? `[RL-Bot] Search mode: lookahead (topK=${lookaheadSettings.topK}, horizon=${lookaheadSettings.horizon}, ` +
          `rollouts=${lookaheadSettings.rolloutsPerAction}, simRollouts=${lookaheadSettings.simRolloutsOnHidden}, ` +
          `piklTemp=${lookaheadSettings.piklTemp})`
      : `[RL-Bot] Search mode: raw`
  );

  const allAiUserIds = new Set(aiUserIds);
  const bots = aiUserIds.map(
    (userId, botIndex) =>
      new RlWebSocketBot({
        userId,
        botIndex,
        allAiUserIds,
        gameId,
        gameWsUrl,
        inferenceAct: actFn,
        evalBatchFn,
        lookahead: lookaheadSettings,
        botDelayMs,
        encoderVersion
      })
  );

  for (const bot of bots) {
    bot.start();
  }

  process.on("SIGINT", () => {
    for (const bot of bots) bot.stop();
    process.exit(0);
  });
  process.on("SIGTERM", () => {
    for (const bot of bots) bot.stop();
    process.exit(0);
  });
}

if (require.main === module) {
  main().catch((err) => {
    console.error("[RL-Bot] Fatal startup error:", err);
    process.exit(1);
  });
}
