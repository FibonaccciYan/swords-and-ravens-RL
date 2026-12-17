// Always import headlessEnv first so window timers and EntireGame import order are initialized
import {
  applyAction,
  createHeadlessGame,
  createPrng,
  getWaitedUsers,
  isGameFinished
} from "./headlessEnv";

import _ from "lodash";
import BetterMap from "../src/utils/BetterMap";
import EntireGame, { SerializedEntireGame } from "../src/common/EntireGame";
import User from "../src/server/User";
import Player from "../src/common/ingame-game-state/Player";
import Game from "../src/common/ingame-game-state/game-data-structure/Game";
import House from "../src/common/ingame-game-state/game-data-structure/House";
import HouseCard from "../src/common/ingame-game-state/game-data-structure/house-card/HouseCard";
import Region from "../src/common/ingame-game-state/game-data-structure/Region";
import Unit from "../src/common/ingame-game-state/game-data-structure/Unit";
import UnitType from "../src/common/ingame-game-state/game-data-structure/UnitType";
import Order from "../src/common/ingame-game-state/game-data-structure/Order";
import ConsolidatePowerOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";
import DefenseMusterOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/DefenseMusterOrderType";
import unitTypes, {
  footman,
  knight,
  ship,
  siegeEngine
} from "../src/common/ingame-game-state/game-data-structure/unitTypes";
import { ClientMessage } from "../src/messages/ClientMessage";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ReplaceOrderGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/replace-order-game-state/ReplaceOrderGameState";
import SeeTopWildlingCardGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/see-top-wildling-card-game-state/SeeTopWildlingCardGameState";
import ResolveSingleRaidOrderGameState from "../src/common/ingame-game-state/action-game-state/resolve-raid-order-game-state/resolve-single-raid-order-game-state/ResolveSingleRaidOrderGameState";
import ResolveSingleMarchOrderGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
import CallForSupportAgainstNeutralForceGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/call-for-support-against-neutral-force-game-state/CallForSupportAgainstNeutralForceGameState";
import TakeControlOfEnemyPortGameState from "../src/common/ingame-game-state/take-control-of-enemy-port-game-state/TakeControlOfEnemyPortGameState";
import DeclareSupportGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/declare-support-game-state/DeclareSupportGameState";
import ChooseHouseCardGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import UseValyrianSteelBladeGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/use-valyrian-steel-blade-game-state/UseValyrianSteelBladeGameState";
import ResolveSingleConsolidatePowerGameState from "../src/common/ingame-game-state/action-game-state/resolve-consolidate-power-game-state/resolve-single-consolidate-power-game-state/ResolveSingleConsolidatePowerGameState";
import PlayerMusteringGameState, {
  Mustering,
  PlayerMusteringType
} from "../src/common/ingame-game-state/westeros-game-state/mustering-game-state/player-mustering-game-state/PlayerMusteringGameState";
import BiddingGameState from "../src/common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ResolveTiesGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/resolve-ties-game-state/ResolveTiesGameState";
import DistributePowerTokensGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/distribute-power-tokens-game-state/DistributePowerTokensGameState";
import PlayerReconcileArmiesGameState from "../src/common/ingame-game-state/westeros-game-state/reconcile-armies-game-state/player-reconcile-armies-game-state/PlayerReconcileArmiesGameState";
import SimpleChoiceGameState from "../src/common/ingame-game-state/simple-choice-game-state/SimpleChoiceGameState";
import SelectRegionGameState from "../src/common/ingame-game-state/select-region-game-state/SelectRegionGameState";
import SelectUnitsGameState from "../src/common/ingame-game-state/select-units-game-state/SelectUnitsGameState";
import SelectHouseCardGameState from "../src/common/ingame-game-state/select-house-card-game-state/SelectHouseCardGameState";
import SelectOrdersGameState from "../src/common/ingame-game-state/select-orders-game-state/SelectOrdersGameState";
import SelectWesterosCardGameState from "../src/common/ingame-game-state/select-westeros-card-game-state/SelectWesterosCardGameState";

import {
  bidAction,
  choiceAction,
  CpModeChoice,
  DeclareSupportChoice,
  decodeAction,
  DecodedAction,
  formatAction,
  houseCardAction,
  MarchLeavePtChoice,
  MAX_BID_AMOUNT,
  MicroPhase,
  MusterUnitAction,
  NUM_CHOICES,
  NUM_ORDERS,
  orderAction,
  RavenModeChoice,
  regionAction,
  SeeTopWildlingChoice,
  SelectUnitTypeAction,
  skipOrDoneAction,
  unitAction,
  UseVsbChoice
} from "./actionSpace";
import orders from "../src/common/ingame-game-state/game-data-structure/orders";
import {
  CanonicalSpec,
  encodeState,
  EncoderVersion,
  getCanonicalSpec,
  MicroContext,
  PlayerCount,
  StaticMetadata
} from "./stateEncoder";

export interface AgotMicroStepEnvOptions {
  playerCount: PlayerCount;
  seed?: number;
  encoderVersion?: EncoderVersion;
}

export interface MicroStepResult {
  currentPlayer: number;
  microPhase: MicroPhase;
  regionObs: Float32Array;
  globalObs: Float32Array;
  actionMask: Uint8Array;
  done: boolean;
  terminalRewards: number[];
  shapingRewards: number[];
  winner: number;
  rounds: number;
  episodeSteps: number;
}

export type EnvStepResult = MicroStepResult;

export interface SerializedStagingMustering {
  fromUnitId: number | null;
  regionId: string;
  toUnitTypeId: string;
  affectedUnitId?: number;
}

export interface StagingSnapshot {
  ravenModePicked: boolean;
  ravenRegionId: string | null;
  raidOriginId: string | null;
  marchOriginId: string | null;
  marchUnitIds: number[];
  marchUnitIdx: number;
  marchMoves: [string, number[]][];
  marchReadyForLeavePt: boolean;
  cpRegionId: string | null;

  musterInitialized: boolean;
  musterSingleRegionOnly: boolean;
  musterOriginPicked: boolean;
  musterOriginIds: string[];
  musterOriginIdx: number;
  musterMap: [string, SerializedStagingMustering[]][];

  tiesInitialized: boolean;
  tiesResolvedHouseIds: string[][];
  tiesGroupIdx: number;
  tiesCurrentGroupHouseIds: string[];
  tiesRemainingHouseIds: string[];

  reconcileRemoved: [string, number[]][];
  reconcileRegionId: string | null;

  selectUnitsSelectedIds: number[];
  selectUnitsRegionId: string | null;
  selectOrdersSelectedIds: string[];
  distributePtMap: [string, number][];
}

export interface EnvFastSnapshot {
  gameJson: string;
  staging: StagingSnapshot;
  episodeSteps: number;
}

interface ActingAgent {
  user: User;
  player: Player;
  house: House;
  houseIdx: number;
}

interface UnitDisambiguationOption {
  actionIdx: number;
  unit: Unit;
}

interface LegalMusterOption {
  actionId: number;
  mustering: Mustering;
}

function unitTypeSortOrder(ut: UnitType): number {
  if (ut === footman) return 0;
  if (ut === knight) return 1;
  if (ut === siegeEngine) return 2;
  if (ut === ship) return 3;
  return 4;
}

function sortUnitsCanonically(units: readonly Unit[]): Unit[] {
  return [...units].sort((a, b) => {
    const tDiff = unitTypeSortOrder(a.type) - unitTypeSortOrder(b.type);
    if (tDiff !== 0) return tDiff;
    if (a.wounded !== b.wounded) return a.wounded ? 1 : -1;
    return a.id - b.id;
  });
}

function getUnitDisambiguationOptions(units: readonly Unit[]): UnitDisambiguationOption[] {
  const sorted = sortUnitsCanonically(units);
  if (sorted.length === 0) {
    return [];
  }

  const first = sorted[0];
  if (sorted.every((u) => u.type === first.type && u.wounded === first.wounded)) {
    // Only one equivalence class; caller can auto-pick if skipping is disallowed
    const fallbackIdx =
      first.wounded
        ? SelectUnitTypeAction.WOUNDED_FIRST
        : unitTypeToSelectActionIdx(first.type);
    return [{ actionIdx: fallbackIdx, unit: first }];
  }

  const options: UnitDisambiguationOption[] = [];
  const typePairs: [number, UnitType][] = [
    [SelectUnitTypeAction.FOOTMAN, footman],
    [SelectUnitTypeAction.KNIGHT, knight],
    [SelectUnitTypeAction.SIEGE, siegeEngine],
    [SelectUnitTypeAction.SHIP, ship]
  ];

  for (const [actionIdx, ut] of typePairs) {
    const standing = sorted.find((u) => u.type === ut && !u.wounded);
    const anyOfType = standing ?? sorted.find((u) => u.type === ut);
    if (anyOfType) {
      options.push({ actionIdx, unit: anyOfType });
    }
  }

  const woundedUnits = sorted.filter((u) => u.wounded);
  if (woundedUnits.length > 0) {
    options.push({
      actionIdx: SelectUnitTypeAction.WOUNDED_FIRST,
      unit: woundedUnits[0]
    });
  }

  // Fallback for unexpected unit types (e.g. dragon in non-base setups)
  if (options.length === 0) {
    options.push({ actionIdx: SelectUnitTypeAction.FOOTMAN, unit: sorted[0] });
  }

  return options;
}

function unitTypeToSelectActionIdx(ut: UnitType): number {
  if (ut === footman) return SelectUnitTypeAction.FOOTMAN;
  if (ut === knight) return SelectUnitTypeAction.KNIGHT;
  if (ut === siegeEngine) return SelectUnitTypeAction.SIEGE;
  if (ut === ship) return SelectUnitTypeAction.SHIP;
  return SelectUnitTypeAction.FOOTMAN;
}

function musteringRuleToUnitActionIdx(from: Unit | null, to: UnitType): number | null {
  if (from === null) {
    if (to === footman) return MusterUnitAction.FOOTMAN;
    if (to === knight) return MusterUnitAction.KNIGHT;
    if (to === siegeEngine) return MusterUnitAction.SIEGE;
    return null;
  }
  if (from.type === footman) {
    if (to === knight) return MusterUnitAction.UPGRADE_KNIGHT;
    if (to === siegeEngine) return MusterUnitAction.UPGRADE_SIEGE;
  }
  return null;
}

function getHouseCardSlot(
  hc: HouseCard,
  game: Game,
  spec: CanonicalSpec
): number | null {
  const ownerId =
    hc.houseId ??
    game.houses.values.find((h) => h.houseCards.has(hc.id))?.id;
  if (!ownerId) {
    return null;
  }
  const slot = spec.houseCardSlotByHouse.get(ownerId)?.get(hc.id);
  return slot !== undefined ? slot : null;
}

export type DriverDecisionResult =
  | {
      kind: "message-ready";
      message: ClientMessage;
      house: House;
      houseIdx: number;
      leafName: string;
      microPhase: MicroPhase;
    }
  | {
      kind: "need-action";
      house: House;
      houseIdx: number;
      leafName: string;
      microPhase: MicroPhase;
      regionObs: Float32Array;
      globalObs: Float32Array;
      actionMask: Uint8Array;
      applyAction: (action: number) => ClientMessage | null;
    };

/**
 * Reusable micro-step decision driver for a single EntireGame instance.
 * Shared by both offline RL training (AgotMicroStepEnv) and live WebSocket bots (rlWsBot).
 */
export class MicroStepDecisionDriver {
  readonly playerCount: PlayerCount;
  readonly encoderVersion: EncoderVersion;
  readonly spec: CanonicalSpec;
  readonly numRegions: number;
  readonly actionDim: number;

  private entireGame!: EntireGame;
  private pendingMessage: ClientMessage | null = null;

  // Staging state for multi-micro-step ClientMessages (cleared on every message emission)
  private ravenModePicked = false;
  private ravenRegion: Region | null = null;
  private raidOrigin: Region | null = null;
  private marchOrigin: Region | null = null;
  private marchUnits: Unit[] = [];
  private marchUnitIdx = 0;
  private marchMoves: BetterMap<Region, Unit[]> = new BetterMap();
  private marchReadyForLeavePt = false;
  private cpRegion: Region | null = null;

  private musterInitialized = false;
  private musterSingleRegionOnly = false;
  private musterOriginPicked = false;
  private musterOrigins: Region[] = [];
  private musterOriginIdx = 0;
  private musterMap: BetterMap<Region, Mustering[]> = new BetterMap();

  private tiesInitialized = false;
  private tiesResolved: House[][] = [];
  private tiesGroupIdx = 0;
  private tiesCurrentGroup: House[] = [];
  private tiesRemaining: House[] = [];

  private reconcileRemoved: BetterMap<Region, Unit[]> = new BetterMap();
  private reconcileRegion: Region | null = null;

  private selectUnitsSelected: Unit[] = [];
  private selectUnitsRegion: Region | null = null;
  private selectOrdersSelected: Region[] = [];
  private distributePtMap: Map<House, number> = new Map();

  constructor(playerCount: PlayerCount, encoderVersion: EncoderVersion = 1) {
    this.playerCount = playerCount;
    this.encoderVersion = encoderVersion;
    this.spec = getCanonicalSpec(this.playerCount, this.encoderVersion);
    this.numRegions = this.spec.metadata.numRegions;
    this.actionDim = this.spec.metadata.actionDim;
  }

  getMetadata(): StaticMetadata {
    return this.spec.metadata;
  }

  resetStaging(): void {
    this.pendingMessage = null;
    this.ravenModePicked = false;
    this.ravenRegion = null;
    this.raidOrigin = null;
    this.marchOrigin = null;
    this.marchUnits = [];
    this.marchUnitIdx = 0;
    this.marchMoves = new BetterMap();
    this.marchReadyForLeavePt = false;
    this.cpRegion = null;

    this.musterInitialized = false;
    this.musterSingleRegionOnly = false;
    this.musterOriginPicked = false;
    this.musterOrigins = [];
    this.musterOriginIdx = 0;
    this.musterMap = new BetterMap();

    this.tiesInitialized = false;
    this.tiesResolved = [];
    this.tiesGroupIdx = 0;
    this.tiesCurrentGroup = [];
    this.tiesRemaining = [];

    this.reconcileRemoved = new BetterMap();
    this.reconcileRegion = null;

    this.selectUnitsSelected = [];
    this.selectUnitsRegion = null;
    this.selectOrdersSelected = [];
    this.distributePtMap = new Map();
  }

  /**
   * Export pure JSON-serializable staging snapshot (IDs & primitives only; no live objects).
   */
  exportStagingSnapshot(): StagingSnapshot {
    return {
      ravenModePicked: this.ravenModePicked,
      ravenRegionId: this.ravenRegion ? this.ravenRegion.id : null,
      raidOriginId: this.raidOrigin ? this.raidOrigin.id : null,
      marchOriginId: this.marchOrigin ? this.marchOrigin.id : null,
      marchUnitIds: this.marchUnits.map((u) => u.id),
      marchUnitIdx: this.marchUnitIdx,
      marchMoves: this.marchMoves.entries.map(([r, us]) => [
        r.id,
        us.map((u) => u.id)
      ]),
      marchReadyForLeavePt: this.marchReadyForLeavePt,
      cpRegionId: this.cpRegion ? this.cpRegion.id : null,

      musterInitialized: this.musterInitialized,
      musterSingleRegionOnly: this.musterSingleRegionOnly,
      musterOriginPicked: this.musterOriginPicked,
      musterOriginIds: this.musterOrigins.map((r) => r.id),
      musterOriginIdx: this.musterOriginIdx,
      musterMap: this.musterMap.entries.map(([orig, recs]) => [
        orig.id,
        recs.map((m) => ({
          fromUnitId: m.from ? m.from.id : null,
          regionId: m.region.id,
          toUnitTypeId: m.to.id,
          ...(m.affectedUnit ? { affectedUnitId: m.affectedUnit.id } : {})
        }))
      ]),

      tiesInitialized: this.tiesInitialized,
      tiesResolvedHouseIds: this.tiesResolved.map((group) => group.map((h) => h.id)),
      tiesGroupIdx: this.tiesGroupIdx,
      tiesCurrentGroupHouseIds: this.tiesCurrentGroup.map((h) => h.id),
      tiesRemainingHouseIds: this.tiesRemaining.map((h) => h.id),

      reconcileRemoved: this.reconcileRemoved.entries.map(([r, us]) => [
        r.id,
        us.map((u) => u.id)
      ]),
      reconcileRegionId: this.reconcileRegion ? this.reconcileRegion.id : null,

      selectUnitsSelectedIds: this.selectUnitsSelected.map((u) => u.id),
      selectUnitsRegionId: this.selectUnitsRegion ? this.selectUnitsRegion.id : null,
      selectOrdersSelectedIds: this.selectOrdersSelected.map((r) => r.id),
      distributePtMap: Array.from(this.distributePtMap.entries()).map(([h, n]) => [
        h.id,
        n
      ])
    };
  }

  /**
   * Restore staging snapshot onto a cloned EntireGame, rebinding all Region/Unit/House references.
   */
  importStagingSnapshot(snap: StagingSnapshot, entireGame: EntireGame): void {
    const ingame = entireGame.ingameGameState;
    if (!ingame) {
      throw new Error("importStagingSnapshot called outside IngameGameState");
    }
    const game = ingame.game;
    const world = game.world;

    this.entireGame = entireGame;
    this.pendingMessage = null;

    this.ravenModePicked = snap.ravenModePicked;
    this.ravenRegion = snap.ravenRegionId ? world.regions.get(snap.ravenRegionId) : null;
    this.raidOrigin = snap.raidOriginId ? world.regions.get(snap.raidOriginId) : null;
    this.marchOrigin = snap.marchOriginId ? world.regions.get(snap.marchOriginId) : null;
    this.marchUnits = snap.marchUnitIds.map((uid) => world.getUnitById(uid));
    this.marchUnitIdx = snap.marchUnitIdx;
    this.marchMoves = new BetterMap(
      snap.marchMoves.map(([rId, uIds]) => [
        world.regions.get(rId),
        uIds.map((uid) => world.getUnitById(uid))
      ])
    );
    this.marchReadyForLeavePt = snap.marchReadyForLeavePt;
    this.cpRegion = snap.cpRegionId ? world.regions.get(snap.cpRegionId) : null;

    this.musterInitialized = snap.musterInitialized;
    this.musterSingleRegionOnly = snap.musterSingleRegionOnly;
    this.musterOriginPicked = snap.musterOriginPicked;
    this.musterOrigins = snap.musterOriginIds.map((rId) => world.regions.get(rId));
    this.musterOriginIdx = snap.musterOriginIdx;
    this.musterMap = new BetterMap(
      snap.musterMap.map(([origId, recs]) => [
        world.regions.get(origId),
        recs.map((m) => {
          const entry: Mustering = {
            from: m.fromUnitId !== null ? world.getUnitById(m.fromUnitId) : null,
            region: world.regions.get(m.regionId),
            to: unitTypes.get(m.toUnitTypeId)
          };
          if (m.affectedUnitId !== undefined) {
            entry.affectedUnit = world.getUnitById(m.affectedUnitId);
          }
          return entry;
        })
      ])
    );

    this.tiesInitialized = snap.tiesInitialized;
    this.tiesResolved = snap.tiesResolvedHouseIds.map((group) =>
      group.map((hid) => game.houses.get(hid))
    );
    this.tiesGroupIdx = snap.tiesGroupIdx;
    this.tiesCurrentGroup = snap.tiesCurrentGroupHouseIds.map((hid) =>
      game.houses.get(hid)
    );
    this.tiesRemaining = snap.tiesRemainingHouseIds.map((hid) => game.houses.get(hid));

    this.reconcileRemoved = new BetterMap(
      snap.reconcileRemoved.map(([rId, uIds]) => [
        world.regions.get(rId),
        uIds.map((uid) => world.getUnitById(uid))
      ])
    );
    this.reconcileRegion = snap.reconcileRegionId
      ? world.regions.get(snap.reconcileRegionId)
      : null;

    this.selectUnitsSelected = snap.selectUnitsSelectedIds.map((uid) =>
      world.getUnitById(uid)
    );
    this.selectUnitsRegion = snap.selectUnitsRegionId
      ? world.regions.get(snap.selectUnitsRegionId)
      : null;
    this.selectOrdersSelected = snap.selectOrdersSelectedIds.map((rId) =>
      world.regions.get(rId)
    );
    this.distributePtMap = new Map(
      snap.distributePtMap.map(([hid, n]) => [game.houses.get(hid), n])
    );
  }

  private commitMessage(_user: User, message: ClientMessage): void {
    this.pendingMessage = message;
  }

  advanceToDecisionOrMessage(entireGame: EntireGame, user: User): DriverDecisionResult {
    const ingame = entireGame.ingameGameState;
    if (!ingame) {
      throw new Error("advanceToDecisionOrMessage called outside IngameGameState");
    }

    const player = ingame.players.get(user);
    const house = player.house;
    const houseIdx = this.spec.metadata.houseIds.indexOf(house.id);
    if (houseIdx === -1) {
      throw new Error(`House ${house.id} missing from canonical houseIds`);
    }

    const agent: ActingAgent = { user, player, house, houseIdx };
    const MAX_AUTO_ITERS = 1000;

    for (let iter = 0; iter < MAX_AUTO_ITERS; iter++) {
      this.entireGame = entireGame;
      this.pendingMessage = null;

      const leafName = entireGame.leafState.constructor.name;
      const mask = new Uint8Array(this.actionDim);
      const handlers = new Map<number, (decoded: DecodedAction) => void>();
      const context: MicroContext = {
        microPhase: MicroPhase.SIMPLE_CHOICE,
        focusRegion: null,
        focusUnitType: null,
        hasCombatMoveAlready: false,
        musteringPointsLeft: 0,
        stagedTargets: []
      };

      const status = this.prepareCurrentLeaf(agent, context, mask, handlers);

      if (this.pendingMessage !== null) {
        const message = this.pendingMessage;
        this.resetStaging();
        return {
          kind: "message-ready",
          message,
          house,
          houseIdx,
          leafName,
          microPhase: context.microPhase
        };
      }

      if (status === "auto-advanced") {
        continue;
      }

      let hasLegal = false;
      for (let i = 0; i < this.actionDim; i++) {
        if (mask[i] === 1) {
          hasLegal = true;
          break;
        }
      }
      if (!hasLegal) {
        throw new Error(
          `Empty actionMask at leafState=${leafName}, microPhase=${
            MicroPhase[context.microPhase]
          }, house=${house.id}`
        );
      }

      const { regionObs, globalObs } = encodeState(
        entireGame,
        house,
        context,
        this.spec
      );

      return {
        kind: "need-action",
        house,
        houseIdx,
        leafName,
        microPhase: context.microPhase,
        regionObs,
        globalObs,
        actionMask: mask,
        applyAction: (action: number): ClientMessage | null => {
          if (!Number.isInteger(action) || action < 0 || action >= this.actionDim) {
            throw new Error(`Action ${action} out of bounds [0, ${this.actionDim})`);
          }
          if (mask[action] !== 1) {
            const legal: string[] = [];
            for (let i = 0; i < this.actionDim; i++) {
              if (mask[i] === 1) {
                legal.push(
                  `${i}:${formatAction(this.numRegions, i, this.spec.metadata.regionIds)}`
                );
              }
            }
            throw new Error(
              `Illegal action ${action} (${formatAction(
                this.numRegions,
                action,
                this.spec.metadata.regionIds
              )}) in MicroPhase=${MicroPhase[context.microPhase]} for house=${
                house.id
              }. Legal actions: [${legal.join(", ")}]`
            );
          }

          const handler = handlers.get(action);
          if (!handler) {
            throw new Error(
              `Missing handler for masked action ${action} in MicroPhase=${
                MicroPhase[context.microPhase]
              }`
            );
          }

          this.entireGame = entireGame;
          this.pendingMessage = null;
          handler(decodeAction(this.numRegions, action));

          const msg = this.pendingMessage as ClientMessage | null;
          this.pendingMessage = null;
          if (msg !== null) {
            this.resetStaging();
          }
          return msg;
        }
      };
    }

    throw new Error(
      `Exceeded ${MAX_AUTO_ITERS} auto-advance iterations at leafState=${entireGame.leafState.constructor.name}`
    );
  }

  private regionToAction(region: Region): number {
    const idx = this.spec.regionIdToIdx.get(region.id);
    if (idx === undefined) {
      throw new Error(`Region ${region.id} missing from canonical regionIds`);
    }
    return regionAction(this.numRegions, idx);
  }

  private sortRegionsCanonically(regions: readonly Region[]): Region[] {
    const idxMap = this.spec.regionIdToIdx;
    return [...regions].sort((a, b) => (idxMap.get(a.id) ?? 0) - (idxMap.get(b.id) ?? 0));
  }

  private prepareCurrentLeaf(
    agent: ActingAgent,
    ctx: MicroContext,
    mask: Uint8Array,
    handlers: Map<number, (decoded: DecodedAction) => void>
  ): "decision" | "auto-advanced" {
    const ingame = this.entireGame.ingameGameState;
    if (!ingame) {
      throw new Error("prepareCurrentLeaf called outside IngameGameState");
    }
    const game = ingame.game;
    const leaf = this.entireGame.leafState;
    const { user, player, house } = agent;

    // 1. PlaceOrdersGameState
    if (leaf instanceof PlaceOrdersGameState) {
      if (leaf.canReady(player).status) {
        this.commitMessage(user, { type: "ready" });
        return "auto-advanced";
      }

      const possibleRegions = this.sortRegionsCanonically(
        leaf.getPossibleRegionsForOrders(house)
      );
      const unfilled = possibleRegions.filter((r) => !leaf.placedOrders.has(r));
      const availableOrders = leaf.getAvailableOrders(house).filter(
        (o) => o.id >= 1 && o.id <= NUM_ORDERS
      );

      if (unfilled.length === 0 || availableOrders.length === 0) {
        this.commitMessage(user, { type: "ready" });
        return "auto-advanced";
      }

      const targetRegion = unfilled[0];
      const restrictions = leaf.planningGameState.planningRestrictions;
      const nonRestricted = availableOrders.filter(
        (o) => !game.isOrderRestricted(targetRegion, o, restrictions, true)
      );
      const legalOrders = nonRestricted.length > 0 ? nonRestricted : availableOrders;

      ctx.microPhase = MicroPhase.PLACE_ORDER;
      ctx.focusRegion = targetRegion;

      for (const order of legalOrders) {
        const act = orderAction(order.id);
        mask[act] = 1;
        handlers.set(act, (decoded) => {
          if (decoded.type !== "order") return;
          this.commitMessage(user, {
            type: "place-order",
            regionId: targetRegion.id,
            orderId: decoded.orderId
          });
        });
      }
      return "decision";
    }

    // 2. ReplaceOrderGameState (Messenger Raven)
    if (leaf instanceof ReplaceOrderGameState) {
      const candidates = this.getRavenReplaceCandidates(leaf, house);

      if (!this.ravenModePicked) {
        ctx.microPhase = MicroPhase.RAVEN_MODE;

        const skipAct = choiceAction(this.numRegions, RavenModeChoice.SKIP);
        mask[skipAct] = 1;
        handlers.set(skipAct, () => {
          this.commitMessage(user, { type: "skip-replace-order" });
        });

        const wildlingAct = choiceAction(this.numRegions, RavenModeChoice.WILDLING);
        mask[wildlingAct] = 1;
        handlers.set(wildlingAct, () => {
          this.commitMessage(user, { type: "choose-see-top-wildling-card" });
        });

        if (candidates.length > 0) {
          const replaceAct = choiceAction(this.numRegions, RavenModeChoice.REPLACE);
          mask[replaceAct] = 1;
          handlers.set(replaceAct, () => {
            this.ravenModePicked = true;
            if (candidates.length === 1) {
              this.ravenRegion = candidates[0].region;
            }
          });
        }
        return "decision";
      }

      if (this.ravenRegion === null) {
        if (candidates.length === 0) {
          this.commitMessage(user, { type: "skip-replace-order" });
          return "auto-advanced";
        }
        if (candidates.length === 1) {
          this.ravenRegion = candidates[0].region;
          return "auto-advanced";
        }

        ctx.microPhase = MicroPhase.RAVEN_PICK_REGION;
        for (const c of candidates) {
          const act = this.regionToAction(c.region);
          mask[act] = 1;
          handlers.set(act, () => {
            this.ravenRegion = c.region;
          });
        }
        return "decision";
      }

      const region = this.ravenRegion;
      const legalOrders = this.getLegalRavenOrders(leaf, region);
      if (legalOrders.length === 0) {
        this.commitMessage(user, { type: "skip-replace-order" });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.RAVEN_PICK_ORDER;
      ctx.focusRegion = region;
      for (const order of legalOrders) {
        const act = orderAction(order.id);
        mask[act] = 1;
        handlers.set(act, (decoded) => {
          if (decoded.type !== "order") return;
          this.commitMessage(user, {
            type: "replace-order",
            regionId: region.id,
            orderId: decoded.orderId
          });
        });
      }
      return "decision";
    }

    // 3. SeeTopWildlingCardGameState
    if (leaf instanceof SeeTopWildlingCardGameState) {
      ctx.microPhase = MicroPhase.SEE_TOP_WILDLING;

      const topAct = choiceAction(this.numRegions, SeeTopWildlingChoice.TOP);
      mask[topAct] = 1;
      handlers.set(topAct, () => {
        this.commitMessage(user, {
          type: "choose-top-wildling-card-action",
          action: 0
        });
      });

      const bottomAct = choiceAction(this.numRegions, SeeTopWildlingChoice.BOTTOM);
      mask[bottomAct] = 1;
      handlers.set(bottomAct, () => {
        this.commitMessage(user, {
          type: "choose-top-wildling-card-action",
          action: 1
        });
      });
      return "decision";
    }

    // 4. ResolveSingleRaidOrderGameState
    if (leaf instanceof ResolveSingleRaidOrderGameState) {
      const raidOrders = leaf.resolveRaidOrderGameState.getRegionsWithRaidOrderOfHouse(
        leaf.house
      );

      if (this.raidOrigin === null) {
        if (raidOrders.length === 1) {
          this.raidOrigin = raidOrders[0][0];
          return "auto-advanced";
        }
        ctx.microPhase = MicroPhase.RAID_PICK_ORIGIN;
        for (const [r] of raidOrders) {
          const act = this.regionToAction(r);
          mask[act] = 1;
          handlers.set(act, () => {
            this.raidOrigin = r;
          });
        }
        return "decision";
      }

      const origin = this.raidOrigin;
      const entry = raidOrders.find(([r]) => r === origin);
      if (!entry) {
        throw new Error(`Staged raid origin ${origin.id} no longer has a raid order`);
      }
      const targets = leaf.getRaidableRegions(origin, entry[1]);
      if (targets.length === 0) {
        this.commitMessage(user, {
          type: "resolve-raid",
          orderRegionId: origin.id,
          targetRegionId: null
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.RAID_PICK_TARGET;
      ctx.focusRegion = origin;

      for (const t of targets) {
        const act = this.regionToAction(t);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, {
            type: "resolve-raid",
            orderRegionId: origin.id,
            targetRegionId: t.id
          });
        });
      }

      const skipAct = skipOrDoneAction(this.numRegions);
      mask[skipAct] = 1;
      handlers.set(skipAct, () => {
        this.commitMessage(user, {
          type: "resolve-raid",
          orderRegionId: origin.id,
          targetRegionId: null
        });
      });
      return "decision";
    }

    // 5. ResolveSingleMarchOrderGameState
    if (leaf instanceof ResolveSingleMarchOrderGameState) {
      const marchRegions = this.sortRegionsCanonically(leaf.getRegionsWithMarchOrder());

      if (this.marchOrigin === null) {
        if (marchRegions.length === 1) {
          this.initMarchForOrigin(leaf, marchRegions[0]);
          return "auto-advanced";
        }
        ctx.microPhase = MicroPhase.MARCH_PICK_ORIGIN;
        for (const r of marchRegions) {
          const act = this.regionToAction(r);
          mask[act] = 1;
          handlers.set(act, () => {
            this.initMarchForOrigin(leaf, r);
          });
        }
        return "decision";
      }

      const startRegion = this.marchOrigin;

      if (!this.marchReadyForLeavePt) {
        while (this.marchUnitIdx < this.marchUnits.length) {
          const unit = this.marchUnits[this.marchUnitIdx];
          const validTargets = this.getValidMarchTargetsForUnit(
            leaf,
            startRegion,
            this.marchMoves,
            unit
          );

          if (validTargets.length === 0) {
            // Only option for this unit is to stay in place
            this.marchUnitIdx += 1;
            continue;
          }

          ctx.microPhase = MicroPhase.MARCH_ASSIGN_UNIT;
          ctx.focusRegion = startRegion;
          ctx.focusUnitType = unit.type;
          ctx.hasCombatMoveAlready =
            leaf.getMovesThatTriggerAttack(this.marchMoves.entries).length > 0;
          ctx.stagedTargets = [...this.marchMoves.keys];

          for (const target of validTargets) {
            const act = this.regionToAction(target);
            mask[act] = 1;
            handlers.set(act, () => {
              const existing = this.marchMoves.tryGet(target, null);
              if (existing) {
                existing.push(unit);
              } else {
                this.marchMoves.set(target, [unit]);
              }
              this.marchUnitIdx += 1;
            });
          }

          const stayAct = skipOrDoneAction(this.numRegions);
          mask[stayAct] = 1;
          handlers.set(stayAct, () => {
            this.marchUnitIdx += 1;
          });
          return "decision";
        }

        // All units processed
        if (leaf.canLeavePowerToken(startRegion, this.marchMoves).success) {
          this.marchReadyForLeavePt = true;
          return "auto-advanced";
        }
        this.submitMarch(leaf, user, false);
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.MARCH_LEAVE_PT;
      ctx.focusRegion = startRegion;
      ctx.stagedTargets = [...this.marchMoves.keys];

      const noPtAct = choiceAction(this.numRegions, MarchLeavePtChoice.NO);
      mask[noPtAct] = 1;
      handlers.set(noPtAct, () => {
        this.submitMarch(leaf, user, false);
      });

      const yesPtAct = choiceAction(this.numRegions, MarchLeavePtChoice.YES);
      mask[yesPtAct] = 1;
      handlers.set(yesPtAct, () => {
        this.submitMarch(leaf, user, true);
      });
      return "decision";
    }

    // 6. DeclareSupportGameState
    if (leaf instanceof DeclareSupportGameState) {
      const combat = leaf.combatGameState;
      const restrictedToSelf = combat.isRestrictedToHimself(leaf.house);
      ctx.microPhase = MicroPhase.DECLARE_SUPPORT;

      const noneAct = choiceAction(this.numRegions, DeclareSupportChoice.NONE);
      mask[noneAct] = 1;
      handlers.set(noneAct, () => {
        this.commitMessage(user, {
          type: "declare-support",
          supportedHouseId: null
        });
      });

      if (!restrictedToSelf || combat.attacker === leaf.house) {
        const atkAct = choiceAction(this.numRegions, DeclareSupportChoice.ATTACKER);
        mask[atkAct] = 1;
        handlers.set(atkAct, () => {
          this.commitMessage(user, {
            type: "declare-support",
            supportedHouseId: combat.attacker.id
          });
        });
      }

      if (!restrictedToSelf || combat.defender === leaf.house) {
        const defAct = choiceAction(this.numRegions, DeclareSupportChoice.DEFENDER);
        mask[defAct] = 1;
        handlers.set(defAct, () => {
          this.commitMessage(user, {
            type: "declare-support",
            supportedHouseId: combat.defender.id
          });
        });
      }
      return "decision";
    }

    // 7. ChooseHouseCardGameState
    if (leaf instanceof ChooseHouseCardGameState) {
      const commandedHouse = leaf.combatGameState.getCommandedHouseInCombat(house);
      const choosable = leaf.getChoosableCards(commandedHouse);
      ctx.microPhase = MicroPhase.CHOOSE_HOUSE_CARD;

      for (const hc of choosable) {
        const slot = getHouseCardSlot(hc, game, this.spec);
        if (slot === null) {
          throw new Error(`HouseCard ${hc.id} missing from canonical houseCardSlotByHouse`);
        }
        const act = houseCardAction(this.numRegions, slot);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, {
            type: "choose-house-card",
            houseCardId: hc.id,
            dontSkipVsbQuestion: false
          });
        });
      }
      return "decision";
    }

    // 8. UseValyrianSteelBladeGameState
    if (leaf instanceof UseValyrianSteelBladeGameState) {
      ctx.microPhase = MicroPhase.USE_VSB;

      const noAct = choiceAction(this.numRegions, UseVsbChoice.NO);
      mask[noAct] = 1;
      handlers.set(noAct, () => {
        this.commitMessage(user, { type: "use-valyrian-steel-blade", use: false });
      });

      const yesAct = choiceAction(this.numRegions, UseVsbChoice.YES);
      mask[yesAct] = 1;
      handlers.set(yesAct, () => {
        this.commitMessage(user, { type: "use-valyrian-steel-blade", use: true });
      });
      return "decision";
    }

    // 9. ResolveSingleConsolidatePowerGameState
    if (leaf instanceof ResolveSingleConsolidatePowerGameState) {
      const available = leaf.parentGameState.getAvailableOrdersOfHouse(leaf.house).entries;

      if (this.cpRegion === null) {
        if (available.length === 1) {
          this.cpRegion = available[0][0];
          return "auto-advanced";
        }
        ctx.microPhase = MicroPhase.CP_PICK_REGION;
        for (const [r] of available) {
          const act = this.regionToAction(r);
          mask[act] = 1;
          handlers.set(act, () => {
            this.cpRegion = r;
          });
        }
        return "decision";
      }

      const region = this.cpRegion;
      const entry = available.find(([r]) => r === region);
      if (!entry) {
        throw new Error(`Staged CP region ${region.id} no longer has a CP order`);
      }
      const orderType = entry[1];

      if (orderType instanceof DefenseMusterOrderType) {
        this.commitMessage(user, {
          type: "resolve-consolidate-power-choice",
          region: region.id,
          musterUnits: true
        });
        return "auto-advanced";
      }

      const canMuster =
        orderType instanceof ConsolidatePowerOrderType &&
        orderType.starred &&
        region.hasStructure;

      if (!canMuster) {
        this.commitMessage(user, {
          type: "resolve-consolidate-power-choice",
          region: region.id,
          gainPowerTokens: true
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.CP_CHOOSE_MODE;
      ctx.focusRegion = region;

      const ptAct = choiceAction(this.numRegions, CpModeChoice.GAIN_PT);
      mask[ptAct] = 1;
      handlers.set(ptAct, () => {
        this.commitMessage(user, {
          type: "resolve-consolidate-power-choice",
          region: region.id,
          gainPowerTokens: true
        });
      });

      const musterAct = choiceAction(this.numRegions, CpModeChoice.MUSTER);
      mask[musterAct] = 1;
      handlers.set(musterAct, () => {
        this.commitMessage(user, {
          type: "resolve-consolidate-power-choice",
          region: region.id,
          musterUnits: true
        });
      });
      return "decision";
    }

    // 10. PlayerMusteringGameState
    if (leaf instanceof PlayerMusteringGameState) {
      if (!this.musterInitialized) {
        this.musterInitialized = true;
        this.musterSingleRegionOnly =
          leaf.type === PlayerMusteringType.STARRED_CONSOLIDATE_POWER ||
          leaf.type === PlayerMusteringType.THE_HORDE_DESCENDS_WILDLING_CARD ||
          leaf.type === PlayerMusteringType.DEFENSE_MUSTER_ORDER;
        this.musterMap = new BetterMap();
        this.musterOrigins = this.sortRegionsCanonically(leaf.regions).filter(
          (r) => this.getLegalMusterOptions(leaf, r, this.musterMap).length > 0
        );
        this.musterOriginIdx = 0;
        this.musterOriginPicked = !this.musterSingleRegionOnly;
      }

      if (this.musterOrigins.length === 0) {
        this.submitMuster(leaf, user);
        return "auto-advanced";
      }

      if (this.musterSingleRegionOnly && !this.musterOriginPicked) {
        if (this.musterOrigins.length === 1) {
          this.musterOriginPicked = true;
          return "auto-advanced";
        }
        ctx.microPhase = MicroPhase.MUSTER_PICK_ORIGIN;
        for (const orig of this.musterOrigins) {
          const act = this.regionToAction(orig);
          mask[act] = 1;
          handlers.set(act, () => {
            this.musterOrigins = [orig];
            this.musterOriginIdx = 0;
            this.musterOriginPicked = true;
          });
        }
        const skipAct = skipOrDoneAction(this.numRegions);
        mask[skipAct] = 1;
        handlers.set(skipAct, () => {
          this.submitMuster(leaf, user);
        });
        return "decision";
      }

      while (this.musterOriginIdx < this.musterOrigins.length) {
        const orig = this.musterOrigins[this.musterOriginIdx];
        const options = this.getLegalMusterOptions(leaf, orig, this.musterMap);
        if (options.length === 0) {
          this.musterOriginIdx += 1;
          continue;
        }

        ctx.microPhase = MicroPhase.MUSTER_ACTION;
        ctx.focusRegion = orig;
        ctx.musteringPointsLeft = leaf.getPointsLeft(orig, this.musterMap);

        for (const opt of options) {
          mask[opt.actionId] = 1;
          handlers.set(opt.actionId, () => {
            const existing = this.musterMap.tryGet(orig, null);
            if (existing) {
              existing.push(opt.mustering);
            } else {
              this.musterMap.set(orig, [opt.mustering]);
            }
            if (!leaf.isMusteringValid(this.musterMap)) {
              const list = this.musterMap.get(orig);
              list.pop();
              if (list.length === 0) {
                this.musterMap.delete(orig);
              }
              this.musterOriginIdx += 1;
            }
          });
        }

        const doneAct = skipOrDoneAction(this.numRegions);
        mask[doneAct] = 1;
        handlers.set(doneAct, () => {
          this.musterOriginIdx += 1;
        });
        return "decision";
      }

      this.submitMuster(leaf, user);
      return "auto-advanced";
    }

    // 11. BiddingGameState
    if (leaf instanceof BiddingGameState) {
      ctx.microPhase = MicroPhase.BID;
      const maxBid = Math.min(house.powerTokens, MAX_BID_AMOUNT);
      for (let amt = 0; amt <= maxBid; amt++) {
        const act = bidAction(this.numRegions, amt);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, { type: "bid", powerTokens: amt });
        });
      }
      return "decision";
    }

    // 12. ResolveTiesGameState
    if (leaf instanceof ResolveTiesGameState) {
      const ties = leaf.getTiesToResolve();
      if (!this.tiesInitialized) {
        this.tiesInitialized = true;
        this.tiesResolved = [];
        this.tiesGroupIdx = 0;
        this.tiesCurrentGroup = [];
        this.tiesRemaining = ties.length > 0 ? [...ties[0].houses] : [];
      }

      while (this.tiesGroupIdx < ties.length && this.tiesRemaining.length <= 1) {
        if (this.tiesRemaining.length === 1) {
          this.tiesCurrentGroup.push(this.tiesRemaining[0]);
        }
        this.tiesResolved.push(this.tiesCurrentGroup);
        this.tiesGroupIdx += 1;
        this.tiesCurrentGroup = [];
        this.tiesRemaining =
          this.tiesGroupIdx < ties.length ? [...ties[this.tiesGroupIdx].houses] : [];
      }

      if (this.tiesGroupIdx >= ties.length) {
        this.commitMessage(user, {
          type: "resolve-ties",
          resolvedTies: this.tiesResolved.map((group) => group.map((h) => h.id))
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.RESOLVE_TIES;
      for (const tiedHouse of this.tiesRemaining) {
        const hIdx = this.spec.houseIdToIdx.get(tiedHouse.id);
        if (hIdx === undefined || hIdx >= NUM_CHOICES) {
          throw new Error(`Invalid house index ${hIdx} for ResolveTies`);
        }
        const act = choiceAction(this.numRegions, hIdx);
        mask[act] = 1;
        handlers.set(act, () => {
          this.tiesCurrentGroup.push(tiedHouse);
          this.tiesRemaining = this.tiesRemaining.filter((h) => h !== tiedHouse);
        });
      }
      return "decision";
    }

    // 13. PlayerReconcileArmiesGameState
    if (leaf instanceof PlayerReconcileArmiesGameState) {
      if (leaf.isEnoughToReconcile(this.reconcileRemoved)) {
        this.pruneAndSubmitReconcile(leaf, user);
        return "auto-advanced";
      }

      if (this.reconcileRegion === null) {
        const candidateRegions: Region[] = [];
        for (const rId of this.spec.metadata.regionIds) {
          const r = game.world.regions.get(rId);
          if (r.getController() !== leaf.house) continue;
          const alreadyRemoved = this.reconcileRemoved.tryGet(r, [] as Unit[]);
          if (r.units.size - alreadyRemoved.length > 1) {
            candidateRegions.push(r);
          }
        }

        if (candidateRegions.length === 0) {
          throw new Error(
            `PlayerReconcileArmiesGameState has no regions with >1 remaining units for ${leaf.house.id}`
          );
        }

        if (candidateRegions.length === 1) {
          this.reconcileRegion = candidateRegions[0];
          return "auto-advanced";
        }

        ctx.microPhase = MicroPhase.RECONCILE_PICK_REGION;
        for (const r of candidateRegions) {
          const act = this.regionToAction(r);
          mask[act] = 1;
          handlers.set(act, () => {
            this.reconcileRegion = r;
          });
        }
        return "decision";
      }

      const region = this.reconcileRegion;
      const alreadyRemoved = this.reconcileRemoved.tryGet(region, [] as Unit[]);
      const remUnits = region.units.values.filter((u) => !alreadyRemoved.includes(u));
      const options = getUnitDisambiguationOptions(remUnits);

      if (options.length <= 1) {
        const chosen = options[0].unit;
        const list = this.reconcileRemoved.tryGet(region, null);
        if (list) list.push(chosen);
        else this.reconcileRemoved.set(region, [chosen]);
        this.reconcileRegion = null;
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.RECONCILE_PICK_UNIT_TYPE;
      ctx.focusRegion = region;
      for (const opt of options) {
        const act = unitAction(this.numRegions, opt.actionIdx);
        mask[act] = 1;
        handlers.set(act, () => {
          const list = this.reconcileRemoved.tryGet(region, null);
          if (list) list.push(opt.unit);
          else this.reconcileRemoved.set(region, [opt.unit]);
          this.reconcileRegion = null;
        });
      }
      return "decision";
    }

    // 14. SimpleChoiceGameState
    if (leaf instanceof SimpleChoiceGameState) {
      ctx.microPhase = MicroPhase.SIMPLE_CHOICE;
      if (leaf.parentGameState instanceof TakeControlOfEnemyPortGameState) {
        ctx.focusRegion = leaf.parentGameState.port;
      } else if (leaf.parentGameState instanceof CallForSupportAgainstNeutralForceGameState) {
        ctx.focusRegion = leaf.parentGameState.currentRegion;
      }

      const numChoices = Math.min(leaf.choices.length, NUM_CHOICES);
      for (let i = 0; i < numChoices; i++) {
        const act = choiceAction(this.numRegions, i);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, { type: "choose-choice", choice: i });
        });
      }
      return "decision";
    }

    // 15. SelectRegionGameState
    if (leaf instanceof SelectRegionGameState) {
      ctx.microPhase = MicroPhase.SELECT_REGION;
      for (const r of leaf.regions) {
        const act = this.regionToAction(r);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, { type: "select-region", region: r.id });
        });
      }
      return "decision";
    }

    // 16. SelectUnitsGameState
    if (leaf instanceof SelectUnitsGameState) {
      const targetCount = Math.min(leaf.count, leaf.possibleUnits.length);
      if (this.selectUnitsSelected.length >= targetCount) {
        this.submitSelectUnits(user);
        return "auto-advanced";
      }

      let remainingPool = leaf.possibleUnits.filter(
        (u) => !this.selectUnitsSelected.includes(u)
      );
      if (leaf.selectedUnitsMustBeOfSameRegion && this.selectUnitsSelected.length > 0) {
        const lockedRegion = this.selectUnitsSelected[0].region;
        remainingPool = remainingPool.filter((u) => u.region === lockedRegion);
      }

      if (remainingPool.length === 0) {
        this.submitSelectUnits(user);
        return "auto-advanced";
      }

      const byRegion = new Map<Region, Unit[]>();
      for (const u of remainingPool) {
        const list = byRegion.get(u.region);
        if (list) list.push(u);
        else byRegion.set(u.region, [u]);
      }

      let eligibleRegions = this.sortRegionsCanonically(Array.from(byRegion.keys()));
      if (
        leaf.selectedUnitsMustBeOfSameRegion &&
        !leaf.canBeSkipped &&
        this.selectUnitsSelected.length === 0
      ) {
        const largeEnough = eligibleRegions.filter(
          (r) => (byRegion.get(r)?.length ?? 0) >= targetCount
        );
        if (largeEnough.length > 0) {
          eligibleRegions = largeEnough;
        }
      }

      if (!leaf.canBeSkipped && eligibleRegions.length === 1) {
        const region = eligibleRegions[0];
        const unitsInRegion = sortUnitsCanonically(byRegion.get(region)!);
        const first = unitsInRegion[0];
        if (unitsInRegion.every((u) => u.type === first.type && u.wounded === first.wounded)) {
          const needed = targetCount - this.selectUnitsSelected.length;
          this.selectUnitsSelected.push(...unitsInRegion.slice(0, needed));
          this.submitSelectUnits(user);
          return "auto-advanced";
        }
      }

      if (this.selectUnitsRegion === null) {
        if (eligibleRegions.length === 1) {
          this.selectUnitsRegion = eligibleRegions[0];
          return "auto-advanced";
        }

        ctx.microPhase = MicroPhase.SELECT_UNITS_PICK_REGION;
        ctx.stagedTargets = _.uniq(this.selectUnitsSelected.map((u) => u.region));
        for (const r of eligibleRegions) {
          const act = this.regionToAction(r);
          mask[act] = 1;
          handlers.set(act, () => {
            this.selectUnitsRegion = r;
          });
        }
        if (leaf.canBeSkipped) {
          const skipAct = skipOrDoneAction(this.numRegions);
          mask[skipAct] = 1;
          handlers.set(skipAct, () => {
            this.submitSelectUnits(user);
          });
        }
        return "decision";
      }

      const region = this.selectUnitsRegion;
      const unitsInRegion = byRegion.get(region) ?? [];
      const options = getUnitDisambiguationOptions(unitsInRegion);

      if (options.length === 1 && !leaf.canBeSkipped) {
        this.selectUnitsSelected.push(options[0].unit);
        this.selectUnitsRegion = null;
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.SELECT_UNITS_PICK_TYPE;
      ctx.focusRegion = region;
      ctx.stagedTargets = _.uniq(this.selectUnitsSelected.map((u) => u.region));

      for (const opt of options) {
        const act = unitAction(this.numRegions, opt.actionIdx);
        mask[act] = 1;
        handlers.set(act, () => {
          this.selectUnitsSelected.push(opt.unit);
          this.selectUnitsRegion = null;
        });
      }

      if (leaf.canBeSkipped) {
        const skipAct = skipOrDoneAction(this.numRegions);
        mask[skipAct] = 1;
        handlers.set(skipAct, () => {
          this.submitSelectUnits(user);
        });
      }
      return "decision";
    }

    // 17. SelectHouseCardGameState
    if (leaf instanceof SelectHouseCardGameState) {
      ctx.microPhase = MicroPhase.SELECT_HOUSE_CARD;
      const usedSlots = new Set<number>();

      for (const hc of leaf.houseCards) {
        let slot = getHouseCardSlot(hc, game, this.spec);
        if (slot === null || usedSlots.has(slot)) {
          // Fallback in unexpected mixed-house card selections
          for (let s = 0; s < 7; s++) {
            if (!usedSlots.has(s)) {
              slot = s;
              break;
            }
          }
        }
        if (slot === null) {
          throw new Error(`Unable to assign canonical slot for houseCard ${hc.id}`);
        }
        usedSlots.add(slot);
        const act = houseCardAction(this.numRegions, slot);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, {
            type: "select-house-card",
            houseCard: hc.id
          });
        });
      }
      return "decision";
    }

    // 18. SelectOrdersGameState
    if (leaf instanceof SelectOrdersGameState) {
      const remaining = this.sortRegionsCanonically(
        leaf.possibleRegions.filter((r) => !this.selectOrdersSelected.includes(r))
      );
      const needed = leaf.count - this.selectOrdersSelected.length;

      if (needed <= 0) {
        this.commitMessage(user, {
          type: "select-orders",
          regions: this.selectOrdersSelected.map((r) => r.id)
        });
        return "auto-advanced";
      }

      if (remaining.length <= needed) {
        const finalRegions = [
          ...this.selectOrdersSelected,
          ...remaining.slice(0, needed)
        ];
        this.commitMessage(user, {
          type: "select-orders",
          regions: finalRegions.map((r) => r.id)
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.SELECT_ORDERS;
      ctx.stagedTargets = [...this.selectOrdersSelected];
      for (const r of remaining) {
        const act = this.regionToAction(r);
        mask[act] = 1;
        handlers.set(act, () => {
          this.selectOrdersSelected.push(r);
        });
      }
      return "decision";
    }

    // 19. SelectWesterosCardGameState
    if (leaf instanceof SelectWesterosCardGameState) {
      const cards = [...leaf.selectableCards].sort((a, b) =>
        a.type.id < b.type.id ? -1 : a.type.id > b.type.id ? 1 : 0
      );
      if (cards.length === 1) {
        this.commitMessage(user, {
          type: "select-westeros-card",
          westerosCardId: cards[0].id,
          deckId: leaf.deckId
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.SELECT_WESTEROS_CARD;
      const count = Math.min(cards.length, NUM_CHOICES);
      for (let i = 0; i < count; i++) {
        const card = cards[i];
        const act = choiceAction(this.numRegions, i);
        mask[act] = 1;
        handlers.set(act, () => {
          this.commitMessage(user, {
            type: "select-westeros-card",
            westerosCardId: card.id,
            deckId: leaf.deckId
          });
        });
      }
      return "decision";
    }

    // 20. DistributePowerTokensGameState
    if (leaf instanceof DistributePowerTokensGameState) {
      let distributedSum = 0;
      for (const val of this.distributePtMap.values()) {
        distributedSum += val;
      }

      if (leaf.bidOfDistributor <= 0 || distributedSum >= leaf.bidOfDistributor) {
        this.commitMessage(user, {
          type: "distribute-power-tokens",
          powerTokensForHouses: Array.from(this.distributePtMap.entries()).map(
            ([h, n]) => [h.id, n]
          )
        });
        return "auto-advanced";
      }

      ctx.microPhase = MicroPhase.DISTRIBUTE_PT;
      for (const h of game.houses.values) {
        if (h === leaf.house) continue;
        const hIdx = this.spec.houseIdToIdx.get(h.id);
        if (hIdx === undefined || hIdx >= NUM_CHOICES) continue;
        const act = choiceAction(this.numRegions, hIdx);
        mask[act] = 1;
        handlers.set(act, () => {
          this.distributePtMap.set(h, (this.distributePtMap.get(h) ?? 0) + 1);
        });
      }

      const doneAct = skipOrDoneAction(this.numRegions);
      mask[doneAct] = 1;
      handlers.set(doneAct, () => {
        this.commitMessage(user, {
          type: "distribute-power-tokens",
          powerTokensForHouses: Array.from(this.distributePtMap.entries()).map(
            ([h, n]) => [h.id, n]
          )
        });
      });
      return "decision";
    }

    throw new Error(`Unhandled leaf GameState: ${leaf.constructor.name}`);
  }

  private getLegalRavenOrders(leaf: ReplaceOrderGameState, region: Region): Order[] {
    const available = leaf
      .getAvailableOrders(region)
      .filter((o) => o.id >= 1 && o.id <= NUM_ORDERS);
    const restrictions = leaf.actionGameState.planningRestrictions;
    const game = leaf.ingameGameState.game;
    const nonRestricted = available.filter(
      (o) => !game.isOrderRestricted(region, o, restrictions, true)
    );
    return nonRestricted.length > 0 ? nonRestricted : available;
  }

  private getRavenReplaceCandidates(
    leaf: ReplaceOrderGameState,
    house: House
  ): { region: Region; orders: Order[] }[] {
    const orderEntries = leaf.actionGameState.getOrdersOfHouse(house);
    const regions = this.sortRegionsCanonically(orderEntries.map(([r]) => r));
    const result: { region: Region; orders: Order[] }[] = [];
    for (const r of regions) {
      const orders = this.getLegalRavenOrders(leaf, r);
      if (orders.length > 0) {
        result.push({ region: r, orders });
      }
    }
    return result;
  }

  private initMarchForOrigin(
    leaf: ResolveSingleMarchOrderGameState,
    origin: Region
  ): void {
    this.marchOrigin = origin;
    this.marchUnits = sortUnitsCanonically(leaf.getValidMarchUnits(origin));
    this.marchUnitIdx = 0;
    this.marchMoves = new BetterMap();
    this.marchReadyForLeavePt = false;
  }

  private buildOrderedMarchMoves(
    leaf: ResolveSingleMarchOrderGameState,
    movesMap: BetterMap<Region, Unit[]>
  ): [Region, Unit[]][] {
    // Non-combat moves precede any combat move so support / supply checks in areValidMoves are consistent
    const nonCombat: [Region, Unit[]][] = [];
    const combat: [Region, Unit[]][] = [];
    for (const [r, us] of movesMap.entries) {
      if (us.length === 0) continue;
      if (leaf.doesMoveTriggerAttack(r)) {
        combat.push([r, [...us]]);
      } else {
        nonCombat.push([r, [...us]]);
      }
    }
    return [...nonCombat, ...combat];
  }

  private buildCandidateMarchMoves(
    leaf: ResolveSingleMarchOrderGameState,
    movesMap: BetterMap<Region, Unit[]>,
    target: Region,
    unit: Unit
  ): [Region, Unit[]][] {
    const copy = new BetterMap<Region, Unit[]>(
      movesMap.entries.map(([r, us]) => [r, [...us]])
    );
    const existing = copy.tryGet(target, null);
    if (existing) {
      existing.push(unit);
    } else {
      copy.set(target, [unit]);
    }
    return this.buildOrderedMarchMoves(leaf, copy);
  }

  private getValidMarchTargetsForUnit(
    leaf: ResolveSingleMarchOrderGameState,
    startRegion: Region,
    movesMap: BetterMap<Region, Unit[]>,
    unit: Unit
  ): Region[] {
    const currentMoves = this.buildOrderedMarchMoves(leaf, movesMap);
    const freshTargets = leaf.getValidTargetRegions(startRegion, currentMoves, [unit]);

    if (movesMap.size === 0) {
      return this.sortRegionsCanonically(freshTargets);
    }

    const hasCombatMove = leaf.getMovesThatTriggerAttack(currentMoves).length > 0;
    const joinTargets = leaf.getUsedButStillValidTargetRegions(startRegion, movesMap, [unit]);
    const joinSet = new Set<Region>(joinTargets);
    const combined = _.uniq([...freshTargets, ...joinTargets]);

    return this.sortRegionsCanonically(combined).filter((target) => {
      if (!hasCombatMove && !joinSet.has(target)) {
        return true;
      }
      const candidateMoves = this.buildCandidateMarchMoves(leaf, movesMap, target, unit);
      return (
        leaf.getMovesThatTriggerAttack(candidateMoves).length <= 1 &&
        leaf.areValidMoves(startRegion, candidateMoves)
      );
    });
  }

  private submitMarch(
    leaf: ResolveSingleMarchOrderGameState,
    user: User,
    leavePowerToken: boolean
  ): void {
    const startRegion = this.marchOrigin;
    if (!startRegion) {
      throw new Error("submitMarch called with null marchOrigin");
    }
    let moves = this.buildOrderedMarchMoves(leaf, this.marchMoves);
    if (!leaf.areValidMoves(startRegion, moves)) {
      moves = [];
    }
    const finalLeavePt =
      leavePowerToken &&
      leaf.canLeavePowerToken(startRegion, new BetterMap(moves)).success;

    this.commitMessage(user, {
      type: "resolve-march-order",
      startingRegionId: startRegion.id,
      moves: moves.map(([r, us]) => [r.id, us.map((u) => u.id)]),
      leavePowerToken: finalLeavePt
    });
  }

  private getLegalMusterOptions(
    leaf: PlayerMusteringGameState,
    orig: Region,
    currentMusterings: BetterMap<Region, Mustering[]>
  ): LegalMusterOption[] {
    const ruleGroups = leaf.getValidMusteringRules(orig, currentMusterings);
    const options: LegalMusterOption[] = [];

    for (const group of ruleGroups) {
      for (const rule of group.rules) {
        const mustering: Mustering = {
          from: rule.from,
          region: group.region,
          to: rule.to
        };

        let actionId: number | null = null;
        if (group.region === orig) {
          const unitActIdx = musteringRuleToUnitActionIdx(rule.from, rule.to);
          if (unitActIdx !== null) {
            actionId = unitAction(this.numRegions, unitActIdx);
          }
        } else if (rule.from === null && rule.to === ship) {
          actionId = this.regionToAction(group.region);
        }

        if (actionId !== null) {
          options.push({ actionId, mustering });
        }
      }
    }

    return options;
  }

  private submitMuster(leaf: PlayerMusteringGameState, user: User): void {
    if (!leaf.isMusteringValid(this.musterMap)) {
      this.musterMap.clear();
    }

    this.commitMessage(user, {
      type: "muster",
      units: this.musterMap.entries
        .filter(([, recs]) => recs.length > 0)
        .map(([orig, recs]) => [
          orig.id,
          recs.map((m) => ({
            from: m.from ? m.from.id : null,
            to: m.to.id,
            region: m.region.id
          }))
        ])
    });
  }

  private pruneAndSubmitReconcile(
    leaf: PlayerReconcileArmiesGameState,
    user: User
  ): void {
    const removed = this.reconcileRemoved;

    let pruned = true;
    while (pruned && leaf.isTooMuchReconciled(removed)) {
      pruned = false;
      for (const [region, units] of removed.entries) {
        for (let i = 0; i < units.length; i++) {
          const testMap = new BetterMap<Region, Unit[]>(
            removed.entries.map(([r, us]) => [r, [...us]])
          );
          const testList = testMap.get(region);
          testList.splice(i, 1);
          if (testList.length === 0) {
            testMap.delete(region);
          }
          if (leaf.isEnoughToReconcile(testMap)) {
            units.splice(i, 1);
            if (units.length === 0) {
              removed.delete(region);
            }
            pruned = true;
            break;
          }
        }
        if (pruned) break;
      }
    }

    this.commitMessage(user, {
      type: "reconcile-armies",
      unitsToRemove: removed.entries.map(([r, us]) => [r.id, us.map((u) => u.id)])
    });
  }

  private submitSelectUnits(user: User): void {
    const grouped = new Map<string, number[]>();
    for (const u of this.selectUnitsSelected) {
      const list = grouped.get(u.region.id);
      if (list) list.push(u.id);
      else grouped.set(u.region.id, [u.id]);
    }
    this.commitMessage(user, {
      type: "select-units",
      units: Array.from(grouped.entries())
    });
  }
}

/**
 * Micro-step RL environment wrapping Swords & Ravens' headless EntireGame.
 * Decomposes multi-part engine ClientMessages into atomic micro-decisions
 * over a unified discrete action space.
 */
export class AgotMicroStepEnv {
  readonly playerCount: PlayerCount;
  readonly encoderVersion: EncoderVersion;
  readonly spec: CanonicalSpec;
  readonly numRegions: number;
  readonly actionDim: number;

  private readonly driver: MicroStepDecisionDriver;
  private rng: () => number;
  private hasReset = false;
  private gameCounter = 0;

  private entireGame!: EntireGame;
  private episodeSteps = 0;
  private done = false;

  private currentAgent: ActingAgent | null = null;
  private currentDecision: Extract<DriverDecisionResult, { kind: "need-action" }> | null = null;
  private currentStepResult: MicroStepResult | null = null;

  constructor(options: AgotMicroStepEnvOptions) {
    this.playerCount = options.playerCount;
    this.encoderVersion = options.encoderVersion ?? 1;
    this.driver = new MicroStepDecisionDriver(this.playerCount, this.encoderVersion);
    this.spec = this.driver.spec;
    this.numRegions = this.driver.numRegions;
    this.actionDim = this.driver.actionDim;
    const initialSeed = options.seed ?? 42;
    this.rng = createPrng(initialSeed);
  }

  getMetadata(): StaticMetadata {
    return this.spec.metadata;
  }

  getEntireGame(): EntireGame {
    if (!this.entireGame) {
      throw new Error("AgotMicroStepEnv has not been reset yet; call reset() first.");
    }
    return this.entireGame;
  }

  getCurrentStepResult(): MicroStepResult {
    if (!this.currentStepResult) {
      throw new Error("AgotMicroStepEnv has no current step result; call reset() first.");
    }
    return this.currentStepResult;
  }

  /**
   * Export an immutable log-stripped JSON snapshot from an arbitrary EntireGame + MicroStepDecisionDriver.
   */
  static exportSnapshotFromState(
    entireGame: EntireGame,
    driver: MicroStepDecisionDriver,
    episodeSteps = 0
  ): EnvFastSnapshot {
    const ingame = entireGame.ingameGameState;
    let serialized: SerializedEntireGame;
    if (!ingame) {
      serialized = entireGame.serializeToClient(null);
    } else {
      const savedLogs = ingame.gameLogManager.logs;
      const savedLastSeen = ingame.gameLogManager.lastSeenLogTimes;
      ingame.gameLogManager.logs = [];
      ingame.gameLogManager.lastSeenLogTimes = new BetterMap();
      try {
        serialized = entireGame.serializeToClient(null);
      } finally {
        ingame.gameLogManager.logs = savedLogs;
        ingame.gameLogManager.lastSeenLogTimes = savedLastSeen;
      }
    }

    return {
      gameJson: JSON.stringify(serialized),
      staging: driver.exportStagingSnapshot(),
      episodeSteps
    };
  }

  /**
   * Export an immutable log-stripped JSON snapshot + driver staging state for MCTS tree cloning.
   */
  exportFastSnapshot(): EnvFastSnapshot {
    return AgotMicroStepEnv.exportSnapshotFromState(
      this.getEntireGame(),
      this.driver,
      this.episodeSteps
    );
  }

  /**
   * Reconstruct an isolated AgotMicroStepEnv from a fast snapshot with MobX proxies detached
   * and callbacks/logs silenced, ready for immediate .step(action) or determinization.
   */
  static fromFastSnapshot(
    snap: EnvFastSnapshot,
    opts: {
      playerCount: PlayerCount;
      encoderVersion?: EncoderVersion;
      seed?: number;
      skipInitialSync?: boolean;
      preferredHouseIdx?: number;
    }
  ): AgotMicroStepEnv {
    const env = new AgotMicroStepEnv({
      playerCount: opts.playerCount,
      encoderVersion: opts.encoderVersion ?? 1,
      seed: opts.seed ?? 42
    });

    const freshData = JSON.parse(snap.gameJson) as SerializedEntireGame;
    const clone = EntireGame.deserializeFromServer(freshData);
    clone.saveGame = () => {};
    clone.onSaveGame = undefined;
    clone.onSendClientMessage = undefined;
    clone.onSendServerMessage = undefined;
    clone.onWaitedUsers = undefined;
    clone.onReadyToStart = undefined;
    clone.onGameEnded = undefined;
    clone.onNewVoteStarted = undefined;
    clone.onBribeForSupport = undefined;
    clone.onBattleResults = undefined;
    clone.onCaptureSentryMessage = undefined;
    for (const u of clone.users.values) {
      // Keep user.connected = false so broadcastCustomToClients skips serializeToClient in rollouts
      u.connected = false;
    }
    if (clone.ingameGameState) {
      clone.ingameGameState.log = () => {};
    }

    env.hasReset = true;
    env.entireGame = clone;
    env.episodeSteps = snap.episodeSteps;
    env.driver.importStagingSnapshot(snap.staging, clone);

    if (!opts.skipInitialSync) {
      env.resyncCurrentStepResult(opts.preferredHouseIdx);
    }

    return env;
  }

  /**
   * Re-encode current observation and refresh decision handlers (e.g. after Fog-of-War determinization).
   * When preferredHouseIdx is provided and that house is waited on, keeps currentPlayer pinned to it.
   */
  resyncCurrentStepResult(preferredHouseIdx?: number): MicroStepResult {
    if (!this.entireGame) {
      throw new Error("AgotMicroStepEnv has no EntireGame loaded.");
    }
    return this.advanceAndBuildResult(
      false,
      new Array<number>(this.playerCount).fill(0),
      preferredHouseIdx
    );
  }

  private withSeededRandom<T>(fn: () => T): T {
    const prevRandom = Math.random;
    Math.random = this.rng;
    try {
      return fn();
    } finally {
      Math.random = prevRandom;
    }
  }

  private applyActionWithShaping(
    user: User,
    houseIdx: number,
    message: ClientMessage,
    shapingRewards: number[]
  ): void {
    const leaf = this.entireGame.leafState;
    const ingame = this.entireGame.ingameGameState;

    if (ingame) {
      const game = ingame.game;
      if (
        leaf instanceof PlayerMusteringGameState &&
        leaf.type === PlayerMusteringType.STARRED_CONSOLIDATE_POWER &&
        message.type === "muster" &&
        message.units.some(([, recs]) => recs.length > 0)
      ) {
        shapingRewards[houseIdx] += 1.0;
      } else if (
        leaf instanceof ResolveSingleConsolidatePowerGameState &&
        message.type === "resolve-consolidate-power-choice" &&
        message.gainPowerTokens === true
      ) {
        const r = game.world.regions.tryGet(message.region, null);
        if (r && r.crownIcons > 0) {
          shapingRewards[houseIdx] += (0.5 * (1 + r.crownIcons)) / 3.0;
        }
      } else if (
        leaf instanceof PlaceOrdersGameState &&
        message.type === "place-order" &&
        (message.orderId === 4 || message.orderId === 5 || message.orderId === 6)
      ) {
        const rIdx = this.spec.regionIdToIdx.get(message.regionId);
        if (rIdx !== undefined) {
          const r = game.world.regions.get(message.regionId);
          const order = orders.get(message.orderId);
          if (
            r.castleLevel > 0 &&
            !game.isOrderRestricted(
              r,
              order,
              leaf.planningGameState.planningRestrictions,
              true
            )
          ) {
            const actingHouse = game.houses.get(this.spec.metadata.houseIds[houseIdx]);
            for (const nIdx of this.spec.neighborIndices[rIdx]) {
              const nRegion = game.world.regions.get(this.spec.metadata.regionIds[nIdx]);
              if (nRegion.units.size > 0 && nRegion.getController() !== actingHouse) {
                shapingRewards[houseIdx] += 0.15;
                break;
              }
            }
          }
        }
      }
    }

    this.withSeededRandom(() => {
      applyAction(this.entireGame, user, message);
    });
  }

  reset(seed?: number): MicroStepResult {
    if (seed !== undefined) {
      this.rng = createPrng(seed);
    } else if (!this.hasReset) {
      // Keep initial rng from constructor on first reset
    }
    this.hasReset = true;
    this.gameCounter += 1;

    this.driver.resetStaging();
    this.episodeSteps = 0;
    this.done = false;
    this.currentAgent = null;
    this.currentDecision = null;
    this.currentStepResult = null;

    const { entireGame } = this.withSeededRandom(() =>
      createHeadlessGame({
        playerCount: this.playerCount,
        gameId: `rl-${this.playerCount}p-${this.gameCounter}`
      })
    );
    this.entireGame = entireGame;

    return this.advanceAndBuildResult(
      false,
      new Array<number>(this.playerCount).fill(0)
    );
  }

  step(action: number): MicroStepResult {
    if (this.done || !this.currentDecision || !this.currentAgent) {
      throw new Error("Cannot call step() after episode has finished; call reset() first.");
    }

    const stepShapingRewards = new Array<number>(this.playerCount).fill(0);
    const maybeMsg = this.currentDecision.applyAction(action);
    this.episodeSteps += 1;

    if (maybeMsg !== null) {
      const agent = this.currentAgent;
      this.applyActionWithShaping(agent.user, agent.houseIdx, maybeMsg, stepShapingRewards);
    }

    return this.advanceAndBuildResult(true, stepShapingRewards);
  }

  private pickActingAgent(preferredHouseIdx?: number): ActingAgent {
    const ingame = this.entireGame.ingameGameState;
    if (!ingame) {
      throw new Error("pickActingAgent called outside IngameGameState");
    }

    const waitedUsers = getWaitedUsers(this.entireGame);
    if (waitedUsers.length === 0) {
      throw new Error(
        `No waited users at non-terminal leafState=${this.entireGame.leafState.constructor.name}`
      );
    }

    let best: ActingAgent | null = null;
    for (const user of waitedUsers) {
      const player = ingame.players.get(user);
      const house = player.house;
      const houseIdx = this.spec.metadata.houseIds.indexOf(house.id);
      if (houseIdx === -1) {
        throw new Error(`House ${house.id} missing from canonical houseIds`);
      }
      if (preferredHouseIdx !== undefined && houseIdx === preferredHouseIdx) {
        return { user, player, house, houseIdx };
      }
      if (!best || houseIdx < best.houseIdx) {
        best = { user, player, house, houseIdx };
      }
    }

    return best as ActingAgent;
  }

  private advanceAndBuildResult(
    collectShaping: boolean,
    stepShapingRewards: number[],
    preferredHouseIdx?: number
  ): MicroStepResult {
    const MAX_AUTO_ITERS = 1000;

    for (let iter = 0; iter < MAX_AUTO_ITERS; iter++) {
      if (isGameFinished(this.entireGame)) {
        return this.buildTerminalResult(stepShapingRewards);
      }

      const agent = this.pickActingAgent(preferredHouseIdx);
      const res = this.driver.advanceToDecisionOrMessage(this.entireGame, agent.user);

      if (res.kind === "message-ready") {
        if (collectShaping) {
          this.applyActionWithShaping(
            agent.user,
            agent.houseIdx,
            res.message,
            stepShapingRewards
          );
        } else {
          this.withSeededRandom(() => {
            applyAction(this.entireGame, agent.user, res.message);
          });
        }
        continue;
      }

      this.done = false;
      this.currentAgent = agent;
      this.currentDecision = res;

      const result: MicroStepResult = {
        currentPlayer: res.houseIdx,
        microPhase: res.microPhase,
        regionObs: res.regionObs,
        globalObs: res.globalObs,
        actionMask: res.actionMask,
        done: false,
        terminalRewards: new Array<number>(this.playerCount).fill(0),
        shapingRewards: stepShapingRewards,
        winner: -1,
        rounds: this.entireGame.ingameGameState?.game.turn ?? 0,
        episodeSteps: this.episodeSteps
      };
      this.currentStepResult = result;
      return result;
    }

    throw new Error(
      `Exceeded ${MAX_AUTO_ITERS} auto-advance iterations at leafState=${this.entireGame.leafState.constructor.name}`
    );
  }

  private buildTerminalResult(stepShapingRewards: number[]): MicroStepResult {
    this.done = true;
    this.currentAgent = null;
    this.currentDecision = null;

    const leaf = this.entireGame.leafState;
    const ingame = this.entireGame.ingameGameState;
    const rewards = new Array<number>(this.playerCount).fill(0);
    let winnerIdx = -1;

    if (leaf instanceof GameEndedGameState) {
      winnerIdx = this.spec.metadata.houseIds.indexOf(leaf.winner.id);
      if (winnerIdx === -1) {
        throw new Error(`Winner house ${leaf.winner.id} missing from canonical houseIds`);
      }
      const loserPenalty = -1.0 / (this.playerCount - 1);
      for (let i = 0; i < this.playerCount; i++) {
        rewards[i] = i === winnerIdx ? 1.0 : loserPenalty;
      }
    }

    const perspectiveHouse =
      leaf instanceof GameEndedGameState
        ? leaf.winner
        : ingame!.game.houses.get(this.spec.metadata.houseIds[0]);

    const terminalContext: MicroContext = {
      microPhase: MicroPhase.SIMPLE_CHOICE,
      focusRegion: null,
      focusUnitType: null,
      hasCombatMoveAlready: false,
      musteringPointsLeft: 0,
      stagedTargets: []
    };

    const { regionObs, globalObs } = encodeState(
      this.entireGame,
      perspectiveHouse,
      terminalContext,
      this.spec
    );

    const result: MicroStepResult = {
      currentPlayer: winnerIdx >= 0 ? winnerIdx : 0,
      microPhase: MicroPhase.SIMPLE_CHOICE,
      regionObs,
      globalObs,
      actionMask: new Uint8Array(this.actionDim),
      done: true,
      terminalRewards: rewards,
      shapingRewards: stepShapingRewards,
      winner: winnerIdx,
      rounds: ingame?.game.turn ?? 0,
      episodeSteps: this.episodeSteps
    };
    this.currentStepResult = result;
    return result;
  }
}
