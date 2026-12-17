// Always import headlessEnv first to initialize window timers and EntireGame import order
import { createHeadlessGame } from "./headlessEnv";

import EntireGame from "../src/common/EntireGame";
import GameState from "../src/common/GameState";
import House from "../src/common/ingame-game-state/game-data-structure/House";
import Order from "../src/common/ingame-game-state/game-data-structure/Order";
import Region from "../src/common/ingame-game-state/game-data-structure/Region";
import UnitType from "../src/common/ingame-game-state/game-data-structure/UnitType";
import { HouseCardState } from "../src/common/ingame-game-state/game-data-structure/house-card/HouseCard";
import ConsolidatePowerOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";
import DefenseMusterOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/DefenseMusterOrderType";
import DefenseOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/DefenseOrderType";
import MarchOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/MarchOrderType";
import RaidOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/RaidOrderType";
import RaidSupportOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/RaidSupportOrderType";
import SupportOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/SupportOrderType";
import { land, port, sea } from "../src/common/ingame-game-state/game-data-structure/regionTypes";
import getStaticWorld from "../src/common/ingame-game-state/game-data-structure/static-data-structure/getStaticWorld";
import StaticRegion from "../src/common/ingame-game-state/game-data-structure/static-data-structure/StaticRegion";
import {
  footman,
  knight,
  ship,
  siegeEngine
} from "../src/common/ingame-game-state/game-data-structure/unitTypes";
import CombatGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/CombatGameState";
import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import BiddingGameState from "../src/common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ClashOfKingsGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/ClashOfKingsGameState";
import DistributePowerTokensGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/distribute-power-tokens-game-state/DistributePowerTokensGameState";
import ResolveTiesGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/resolve-ties-game-state/ResolveTiesGameState";
import WildlingsAttackGameState from "../src/common/ingame-game-state/westeros-game-state/wildlings-attack-game-state/WildlingsAttackGameState";

import {
  getActionDim,
  MicroPhase,
  NUM_HOUSE_CARDS,
  NUM_MICRO_PHASES
} from "./actionSpace";

export type PlayerCount = 3 | 4 | 5 | 6;
export type EncoderVersion = 1 | 2;

export interface StaticMetadata {
  playerCount: PlayerCount;
  encoderVersion: EncoderVersion;
  numRegions: number;
  regionFeatDim: number;
  globalFeatDim: number;
  actionDim: number;
  regionIds: string[];
  houseIds: string[];
  houseCardIdsByHouse: Record<string, string[]>;
  adjacency: number[][];
}

export interface CanonicalSpec {
  metadata: StaticMetadata;
  regionIdToIdx: Map<string, number>;
  staticRegions: StaticRegion[];
  neighborIndices: number[][];
  portAdjacentSeaIdx: Int32Array;
  houseIdToIdx: Map<string, number>;
  houseCardSlotByHouse: Map<string, Map<string, number>>;
}

export interface MicroContext {
  microPhase: MicroPhase;
  focusRegion: Region | null;
  focusUnitType: UnitType | null;
  hasCombatMoveAlready: boolean;
  musteringPointsLeft: number;
  stagedTargets: Region[];
}

export interface EncodedObservation {
  regionObs: Float32Array;
  globalObs: Float32Array;
}

const HOUSE_STATS_DIM = 9 + NUM_HOUSE_CARDS; // 16

const RESTRICTION_WESTEROS_CARD_IDS = new Set<string>([
  "put-to-the-sword",
  "storm-of-swords",
  "rains-of-autumn",
  "sea-of-storms",
  "web-of-lies",
  "feast-for-crows"
]);

function compareAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function safeFloat(value: number): number {
  return Number.isFinite(value) ? value : 0;
}

function assertEncoderVersion(encoderVersion: EncoderVersion): void {
  if (encoderVersion !== 1 && encoderVersion !== 2) {
    throw new Error(`Invalid encoderVersion=${String(encoderVersion)}; expected 1 or 2`);
  }
}

export function getRegionFeatDim(
  playerCount: PlayerCount,
  encoderVersion: EncoderVersion = 1
): number {
  assertEncoderVersion(encoderVersion);
  return encoderVersion === 2 ? 2 * playerCount + 34 : 2 * playerCount + 29;
}

export function getGlobalFeatDim(
  playerCount: PlayerCount,
  encoderVersion: EncoderVersion = 1
): number {
  assertEncoderVersion(encoderVersion);
  return encoderVersion === 2 ? 25 * playerCount + 61 : 19 * playerCount + 50;
}

const canonicalSpecCache = new Map<string, CanonicalSpec>();

/**
 * Builds (and caches) canonical region/house/house-card ordering and adjacency matrix
 * for the requested base-game playerCount (3..6) and encoderVersion (1..2).
 */
export function getCanonicalSpec(
  playerCount: PlayerCount,
  encoderVersion: EncoderVersion = 1
): CanonicalSpec {
  assertEncoderVersion(encoderVersion);
  const cacheKey = `${playerCount}:v${encoderVersion}`;
  const cached = canonicalSpecCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const { entireGame } = createHeadlessGame({
    playerCount,
    gameId: `metadata-${playerCount}p-v${encoderVersion}`
  });
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    throw new Error("Failed to initialize IngameGameState for metadata");
  }

  const game = ingame.game;
  const world = game.world;

  const nonBlockedRegions = world.regions.values
    .filter((r) => !r.isBlocked)
    .sort((a, b) => compareAscii(a.id, b.id));
  const regionIds = nonBlockedRegions.map((r) => r.id);
  const staticWorld = getStaticWorld(entireGame.gameSettings);
  const staticRegions = regionIds.map((id) => staticWorld.staticRegions.get(id));
  const regionIdToIdx = new Map<string, number>();
  regionIds.forEach((id, idx) => regionIdToIdx.set(id, idx));

  const houseIds = game.houses.keys.slice().sort(compareAscii);
  const houseIdToIdx = new Map<string, number>();
  houseIds.forEach((id, idx) => houseIdToIdx.set(id, idx));

  const houseCardIdsByHouse: Record<string, string[]> = {};
  const houseCardSlotByHouse = new Map<string, Map<string, number>>();
  for (const hid of houseIds) {
    const house = game.houses.get(hid);
    const cardIds = house.houseCards.keys.slice().sort(compareAscii);
    houseCardIdsByHouse[hid] = cardIds;
    const slotMap = new Map<string, number>();
    cardIds.forEach((cid, idx) => slotMap.set(cid, idx));
    houseCardSlotByHouse.set(hid, slotMap);
  }

  const numRegions = regionIds.length;
  const adjacency: number[][] = Array.from({ length: numRegions }, () =>
    new Array<number>(numRegions).fill(0)
  );
  const neighborIndices: number[][] = Array.from({ length: numRegions }, () => []);
  const portAdjacentSeaIdx = new Int32Array(numRegions).fill(-1);

  for (let i = 0; i < numRegions; i++) {
    const r = nonBlockedRegions[i];
    for (const neighbor of world.getNeighbouringRegions(r)) {
      const j = regionIdToIdx.get(neighbor.id);
      if (j !== undefined && j !== i) {
        adjacency[i][j] = 1;
        neighborIndices[i].push(j);
        if (staticRegions[i].type === port && staticRegions[j].type === sea) {
          portAdjacentSeaIdx[i] = j;
        }
      }
    }
  }

  const metadata: StaticMetadata = {
    playerCount,
    encoderVersion,
    numRegions,
    regionFeatDim: getRegionFeatDim(playerCount, encoderVersion),
    globalFeatDim: getGlobalFeatDim(playerCount, encoderVersion),
    actionDim: getActionDim(numRegions),
    regionIds,
    houseIds,
    houseCardIdsByHouse,
    adjacency
  };

  const spec: CanonicalSpec = {
    metadata,
    regionIdToIdx,
    staticRegions,
    neighborIndices,
    portAdjacentSeaIdx,
    houseIdToIdx,
    houseCardSlotByHouse
  };
  canonicalSpecCache.set(cacheKey, spec);
  return spec;
}

export function getStaticMetadata(
  playerCount: PlayerCount,
  encoderVersion: EncoderVersion = 1
): StaticMetadata {
  return getCanonicalSpec(playerCount, encoderVersion).metadata;
}

function findAncestorState<T extends GameState<any, any>>(
  leaf: GameState<any, any> | null,
  ctor: abstract new (...args: any[]) => T
): T | null {
  let curr: GameState<any, any> | null = leaf;
  while (curr != null) {
    if (curr instanceof ctor) {
      return curr;
    }
    curr = curr.parentGameState;
  }
  return null;
}

function writeVisibleOrderFeatures(
  out: Float32Array,
  offset: number,
  order: Order
): void {
  const ot = order.type;
  let isMarch = 0;
  let isDefense = 0;
  let isSupport = 0;
  let isCP = 0;
  let isRaid = 0;
  let orderMod = 0;

  if (ot instanceof MarchOrderType) {
    isMarch = 1;
    orderMod = ot.attackModifier;
  } else if (ot instanceof DefenseOrderType) {
    isDefense = 1;
    orderMod = ot.defenseModifier;
  } else if (ot instanceof DefenseMusterOrderType) {
    isDefense = 1;
    orderMod = ot.defenseModifier;
  } else if (ot instanceof SupportOrderType) {
    isSupport = 1;
    orderMod = ot.supportModifier;
  } else if (ot instanceof RaidSupportOrderType) {
    isRaid = 1;
    isSupport = 1;
    orderMod = ot.supportModifier;
  } else if (ot instanceof ConsolidatePowerOrderType) {
    isCP = 1;
  } else if (ot instanceof RaidOrderType) {
    isRaid = 1;
  }

  out[offset] = 0; // hasHiddenOrder
  out[offset + 1] = isMarch;
  out[offset + 2] = isDefense;
  out[offset + 3] = isSupport;
  out[offset + 4] = isCP;
  out[offset + 5] = isRaid;
  out[offset + 6] = ot.starred ? 1 : 0;
  out[offset + 7] = safeFloat(orderMod / 2);
}

/**
 * Fog-of-War compliant observation encoder producing fixed-shape Float32Array tensors.
 */
export function encodeState(
  entireGame: EntireGame,
  actingHouse: House,
  microContext: MicroContext,
  spec: CanonicalSpec
): EncodedObservation {
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    throw new Error("encodeState called outside IngameGameState");
  }

  const game = ingame.game;
  const world = game.world;
  const leaf = entireGame.leafState;
  const { metadata, houseIdToIdx } = spec;
  const P = metadata.playerCount;
  const R = metadata.numRegions;
  const encoderVersion = metadata.encoderVersion;
  const regionFeatDim = metadata.regionFeatDim;
  const globalFeatDim = metadata.globalFeatDim;

  const regionObs = new Float32Array(R * regionFeatDim);
  const globalObs = new Float32Array(globalFeatDim);

  const combat = findAncestorState(leaf, CombatGameState);
  const placeOrders = leaf instanceof PlaceOrdersGameState ? leaf : null;
  const stagedTargetSet = new Set<Region>(microContext.stagedTargets);
  const actingIdx = houseIdToIdx.get(actingHouse.id);

  const landCountByHouse = new Int32Array(P);
  const castleCountByHouse = new Int32Array(P);
  const unitCountByHouse = new Int32Array(P);
  const useFastHouseStats = !entireGame.isFeastForCrows && game.targaryen == null;

  // V2 precomputation: O(R + E) board snapshot, enemy march reachability, and economy counters
  let regionsCache: Region[] | null = null;
  let ctrlIdxByRegion: Int8Array | null = null;
  let hasUnitsByRegion: Uint8Array | null = null;
  let marchThreatened: Uint8Array | null = null;
  let armyCountByHouse: Int32Array | null = null;
  let footCountByHouse: Int32Array | null = null;
  let knightCountByHouse: Int32Array | null = null;
  let siegeCountByHouse: Int32Array | null = null;
  let shipCountByHouse: Int32Array | null = null;
  let actingCanUseStarred = false;

  if (encoderVersion === 2) {
    regionsCache = new Array<Region>(R);
    ctrlIdxByRegion = new Int8Array(R);
    hasUnitsByRegion = new Uint8Array(R);
    const hasActiveUnitsByRegion = new Uint8Array(R);
    marchThreatened = new Uint8Array(R);
    armyCountByHouse = new Int32Array(P);
    footCountByHouse = new Int32Array(P);
    knightCountByHouse = new Int32Array(P);
    siegeCountByHouse = new Int32Array(P);
    shipCountByHouse = new Int32Array(P);
    actingCanUseStarred = game.getAllowedCountOfStarredOrders(actingHouse) > 0;

    for (let rIdx = 0; rIdx < R; rIdx++) {
      const r = world.regions.get(metadata.regionIds[rIdx]);
      regionsCache[rIdx] = r;
      const ctrl = r.getController();
      const cIdx = ctrl ? houseIdToIdx.get(ctrl.id) : undefined;
      ctrlIdxByRegion[rIdx] = cIdx !== undefined ? cIdx : -1;

      const uSize = r.units.size;
      if (uSize > 0) {
        hasUnitsByRegion[rIdx] = 1;
        if (cIdx !== undefined && uSize >= 2) {
          armyCountByHouse[cIdx]++;
        }
        let hasActive = false;
        for (const u of r.units.values) {
          if (!u.wounded) {
            hasActive = true;
          }
          const ownerIdx = houseIdToIdx.get(u.allegiance.id);
          if (ownerIdx !== undefined) {
            if (u.type === footman) footCountByHouse[ownerIdx]++;
            else if (u.type === knight) knightCountByHouse[ownerIdx]++;
            else if (u.type === siegeEngine) siegeCountByHouse[ownerIdx]++;
            else if (u.type === ship) shipCountByHouse[ownerIdx]++;
          }
        }
        if (hasActive) {
          hasActiveUnitsByRegion[rIdx] = 1;
        }
      }
    }

    // Direct neighbor enemy march reachability: land->land, sea->sea, port->adjacentSea
    for (let uIdx = 0; uIdx < R; uIdx++) {
      const cIdx = ctrlIdxByRegion[uIdx];
      if (cIdx < 0 || cIdx === actingIdx || hasActiveUnitsByRegion[uIdx] === 0) {
        continue;
      }
      const uType = spec.staticRegions[uIdx].type;
      if (uType === land) {
        for (const vIdx of spec.neighborIndices[uIdx]) {
          if (spec.staticRegions[vIdx].type === land) {
            marchThreatened[vIdx] = 1;
          }
        }
      } else if (uType === sea) {
        for (const vIdx of spec.neighborIndices[uIdx]) {
          if (spec.staticRegions[vIdx].type === sea) {
            marchThreatened[vIdx] = 1;
          }
        }
      } else if (uType === port) {
        const adjSeaIdx = spec.portAdjacentSeaIdx[uIdx];
        if (adjSeaIdx >= 0) {
          marchThreatened[adjSeaIdx] = 1;
        }
      }
    }

    // Sea-bridge connected components per enemy house (ships in ports never bridge)
    const visitedSea = new Uint8Array(R);
    const landStamp = new Int32Array(R);
    const seaQueue: number[] = [];
    const adjLands: number[] = [];
    let currStamp = 0;

    for (let sIdx = 0; sIdx < R; sIdx++) {
      if (visitedSea[sIdx] === 1) continue;
      if (spec.staticRegions[sIdx].type !== sea) continue;
      const ehIdx = ctrlIdxByRegion[sIdx];
      if (ehIdx < 0 || ehIdx === actingIdx || hasUnitsByRegion[sIdx] === 0) continue;

      visitedSea[sIdx] = 1;
      seaQueue.length = 0;
      seaQueue.push(sIdx);
      adjLands.length = 0;
      currStamp++;

      for (let q = 0; q < seaQueue.length; q++) {
        const currSea = seaQueue[q];
        for (const nIdx of spec.neighborIndices[currSea]) {
          const nType = spec.staticRegions[nIdx].type;
          if (nType === sea) {
            if (
              visitedSea[nIdx] === 0 &&
              ctrlIdxByRegion[nIdx] === ehIdx &&
              hasUnitsByRegion[nIdx] === 1
            ) {
              visitedSea[nIdx] = 1;
              seaQueue.push(nIdx);
            }
          } else if (nType === land) {
            if (landStamp[nIdx] !== currStamp) {
              landStamp[nIdx] = currStamp;
              adjLands.push(nIdx);
            }
          }
        }
      }

      let sourceCount = 0;
      let onlySource = -1;
      for (let i = 0; i < adjLands.length; i++) {
        const lIdx = adjLands[i];
        if (ctrlIdxByRegion[lIdx] === ehIdx && hasActiveUnitsByRegion[lIdx] === 1) {
          sourceCount++;
          onlySource = lIdx;
          if (sourceCount >= 2) break;
        }
      }

      if (sourceCount === 1) {
        for (let i = 0; i < adjLands.length; i++) {
          const lIdx = adjLands[i];
          if (lIdx !== onlySource) {
            marchThreatened[lIdx] = 1;
          }
        }
      } else if (sourceCount >= 2) {
        for (let i = 0; i < adjLands.length; i++) {
          marchThreatened[adjLands[i]] = 1;
        }
      }
    }
  }

  // ---------------- Region Features ----------------
  for (let rIdx = 0; rIdx < R; rIdx++) {
    const region = regionsCache ? regionsCache[rIdx] : world.regions.get(metadata.regionIds[rIdx]);
    const sr = spec.staticRegions[rIdx];
    const base = rIdx * regionFeatDim;
    let p = base;

    const castleLevel = sr.castleLevel + region.castleModifier;
    const supplyIcons = sr.supplyIcons + region.barrelModifier;
    const crownIcons = sr.crownIcons + region.crownModifier;
    const rType = sr.type;

    // Static features (6 + P)
    regionObs[p++] = rType === land ? 1 : 0;
    regionObs[p++] = rType === sea ? 1 : 0;
    regionObs[p++] = rType === port ? 1 : 0;
    regionObs[p++] = safeFloat(castleLevel / 2);
    regionObs[p++] = safeFloat(supplyIcons / 2);
    regionObs[p++] = safeFloat(crownIcons / 2);

    const homeHouse = region.superControlPowerToken;
    const homeIdx = homeHouse ? houseIdToIdx.get(homeHouse.id) : undefined;
    for (let h = 0; h < P; h++) {
      regionObs[p++] = homeIdx === h ? 1 : 0;
    }

    // Dynamic features (P + 19)
    const controller = region.getController();
    const ctrlIdx = controller ? houseIdToIdx.get(controller.id) : undefined;
    regionObs[p++] = ctrlIdx === undefined ? 1 : 0;
    for (let h = 0; h < P; h++) {
      regionObs[p++] = ctrlIdx === h ? 1 : 0;
    }

    if (ctrlIdx !== undefined) {
      if (rType === land) landCountByHouse[ctrlIdx]++;
      if (castleLevel > 0) castleCountByHouse[ctrlIdx]++;
      unitCountByHouse[ctrlIdx] += region.units.size;
    }

    regionObs[p++] = safeFloat(region.garrison / 6);
    regionObs[p++] = region.controlPowerToken != null ? 1 : 0;

    let standingFoot = 0;
    let standingKnight = 0;
    let standingSiege = 0;
    let standingShip = 0;
    let woundedFoot = 0;
    let woundedKnight = 0;
    let woundedSiege = 0;
    let woundedShip = 0;

    for (const u of region.units.values) {
      if (u.wounded) {
        if (u.type === footman) woundedFoot++;
        else if (u.type === knight) woundedKnight++;
        else if (u.type === siegeEngine) woundedSiege++;
        else if (u.type === ship) woundedShip++;
      } else {
        if (u.type === footman) standingFoot++;
        else if (u.type === knight) standingKnight++;
        else if (u.type === siegeEngine) standingSiege++;
        else if (u.type === ship) standingShip++;
      }
    }

    regionObs[p++] = safeFloat(standingFoot / 4);
    regionObs[p++] = safeFloat(standingKnight / 4);
    regionObs[p++] = safeFloat(standingSiege / 2);
    regionObs[p++] = safeFloat(standingShip / 4);

    regionObs[p++] = safeFloat(woundedFoot / 4);
    regionObs[p++] = safeFloat(woundedKnight / 4);
    regionObs[p++] = safeFloat(woundedSiege / 2);
    regionObs[p++] = safeFloat(woundedShip / 4);

    // Order features (8 dims), Fog-of-War safe
    if (placeOrders !== null) {
      if (placeOrders.placedOrders.has(region)) {
        const placed = placeOrders.placedOrders.tryGet(region, null);
        if (controller === actingHouse && placed != null) {
          writeVisibleOrderFeatures(regionObs, p, placed);
        } else if (controller !== actingHouse) {
          // Enemy placed orders remain face-down during PlaceOrdersGameState (null on client)
          regionObs[p] = 1;
        }
      }
    } else {
      const onBoard = ingame.ordersOnBoard.tryGet(region, null);
      if (onBoard != null) {
        writeVisibleOrderFeatures(regionObs, p, onBoard);
      }
    }
    p += 8;

    // Micro-step context (4 dims)
    regionObs[p++] = microContext.focusRegion === region ? 1 : 0;
    regionObs[p++] = combat !== null && combat.attackingRegion === region ? 1 : 0;
    regionObs[p++] = combat !== null && combat.defendingRegion === region ? 1 : 0;
    regionObs[p++] = stagedTargetSet.has(region) ? 1 : 0;

    if (encoderVersion === 2) {
      // 1. isEnemyMarchThreatened (0 or 1)
      regionObs[p++] = marchThreatened![rIdx];

      // 2. isEnemyRaidThreatened (0 or 1)
      let raidThreatened = 0;
      for (const nIdx of spec.neighborIndices[rIdx]) {
        const nCtrl = ctrlIdxByRegion![nIdx];
        if (nCtrl >= 0 && nCtrl !== actingIdx && hasUnitsByRegion![nIdx] === 1) {
          const nType = spec.staticRegions[nIdx].type;
          if (nType.kind === rType.kind || nType.canAdditionalyRaid === rType.kind) {
            raidThreatened = 1;
            break;
          }
        }
      }
      regionObs[p++] = raidThreatened;

      // 3. potentialCpPtGain (normalized / 3.0, clamped [0, 1])
      let potentialCpPt = 0;
      if (rType === land) {
        potentialCpPt = (1 + crownIcons) / 3.0;
      } else if (rType === port) {
        const adjSeaIdx = spec.portAdjacentSeaIdx[rIdx];
        if (adjSeaIdx >= 0) {
          const seaCtrlIdx = ctrlIdxByRegion![adjSeaIdx];
          const portOwnerIdx = ctrlIdx !== undefined ? ctrlIdx : actingIdx;
          if (seaCtrlIdx === -1 || seaCtrlIdx === portOwnerIdx) {
            potentialCpPt = 1 / 3.0;
          }
        }
      }
      regionObs[p++] = safeFloat(Math.max(0, Math.min(1, potentialCpPt)));

      // 4. canMusterWithCpStar (0 or 1)
      regionObs[p++] =
        rType === land && castleLevel > 0 && controller === actingHouse && actingCanUseStarred
          ? 1
          : 0;

      // 5. enemyAdjacentStrength (Math.min(1, sum / 8.0))
      let adjEnemyStr = 0;
      if (rType === land) {
        const hasStructure = castleLevel > 0;
        for (const nIdx of spec.neighborIndices[rIdx]) {
          if (spec.staticRegions[nIdx].type !== land) continue;
          const nCtrl = ctrlIdxByRegion![nIdx];
          if (nCtrl >= 0 && nCtrl !== actingIdx && hasUnitsByRegion![nIdx] === 1) {
            for (const u of regionsCache![nIdx].units.values) {
              adjEnemyStr += u.getCombatStrength(hasStructure);
            }
          }
        }
      } else if (rType === sea) {
        for (const nIdx of spec.neighborIndices[rIdx]) {
          const nType = spec.staticRegions[nIdx].type;
          if (nType !== sea && nType !== port) continue;
          const nCtrl = ctrlIdxByRegion![nIdx];
          if (nCtrl >= 0 && nCtrl !== actingIdx && hasUnitsByRegion![nIdx] === 1) {
            for (const u of regionsCache![nIdx].units.values) {
              adjEnemyStr += u.getCombatStrength(false);
            }
          }
        }
      }
      regionObs[p++] = safeFloat(Math.min(1, adjEnemyStr / 8.0));
    }
  }

  // ---------------- Global Features ----------------
  let g = 0;

  globalObs[g++] = safeFloat(game.turn / 10);
  globalObs[g++] = safeFloat(game.wildlingStrength / 12);
  globalObs[g++] = game.valyrianSteelBladeUsed ? 1 : 0;

  // Acting house one-hot (P dims)
  for (let h = 0; h < P; h++) {
    globalObs[g++] = actingIdx === h ? 1 : 0;
  }

  // MicroPhase one-hot (NUM_MICRO_PHASES = 29 dims)
  if (microContext.microPhase >= 0 && microContext.microPhase < NUM_MICRO_PHASES) {
    globalObs[g + microContext.microPhase] = 1;
  }
  g += NUM_MICRO_PHASES;

  // Focus unit type one-hot ([footman, knight, siege, ship], 4 dims)
  const fut = microContext.focusUnitType;
  globalObs[g++] = fut === footman ? 1 : 0;
  globalObs[g++] = fut === knight ? 1 : 0;
  globalObs[g++] = fut === siegeEngine ? 1 : 0;
  globalObs[g++] = fut === ship ? 1 : 0;

  // Marching / mustering micro-context (2 dims)
  globalObs[g++] = microContext.hasCombatMoveAlready ? 1 : 0;
  globalObs[g++] = safeFloat(microContext.musteringPointsLeft / 2);

  // Bidding context ([isIronThrone, isFiefdoms, isKingsCourt, isWildlings], 4 dims)
  let isIronThrone = 0;
  let isFiefdoms = 0;
  let isKingsCourt = 0;
  let isWildlings = 0;
  if (
    leaf instanceof BiddingGameState ||
    leaf instanceof ResolveTiesGameState ||
    leaf instanceof DistributePowerTokensGameState
  ) {
    const parent = leaf.parentGameState;
    if (parent instanceof ClashOfKingsGameState) {
      if (parent.currentTrackI === 0) isIronThrone = 1;
      else if (parent.currentTrackI === 1) isFiefdoms = 1;
      else if (parent.currentTrackI === 2) isKingsCourt = 1;
    } else if (parent instanceof WildlingsAttackGameState) {
      isWildlings = 1;
    }
  }
  globalObs[g++] = isIronThrone;
  globalObs[g++] = isFiefdoms;
  globalObs[g++] = isKingsCourt;
  globalObs[g++] = isWildlings;

  // Combat summary (1 + P + P + 4 = 2P + 5 dims)
  if (combat !== null) {
    globalObs[g++] = 1;
    const atkIdx = houseIdToIdx.get(combat.attacker.id);
    const defIdx = houseIdToIdx.get(combat.defender.id);
    for (let h = 0; h < P; h++) {
      globalObs[g++] = atkIdx === h ? 1 : 0;
    }
    for (let h = 0; h < P; h++) {
      globalObs[g++] = defIdx === h ? 1 : 0;
    }
    globalObs[g++] = safeFloat(combat.getBaseCombatStrength(combat.attacker) / 15);
    globalObs[g++] = safeFloat(combat.getBaseCombatStrength(combat.defender) / 15);
    // attackerHouseCard / defenderHouseCard remain null until both cards are revealed simultaneously
    globalObs[g++] =
      combat.attackerHouseCard != null
        ? safeFloat(combat.getHouseCardCombatStrength(combat.attacker) / 5)
        : 0;
    globalObs[g++] =
      combat.defenderHouseCard != null
        ? safeFloat(combat.getHouseCardCombatStrength(combat.defender) / 5)
        : 0;
  } else {
    g += 1 + P + P + 4;
  }

  // Per-house stats (P * 16 dims)
  for (let h = 0; h < P; h++) {
    const hid = metadata.houseIds[h];
    const house = game.houses.get(hid);

    const vp = useFastHouseStats
      ? Math.min(castleCountByHouse[h], game.victoryPointsCountNeededToWin)
      : game.getVictoryPoints(house);
    const landRegions = useFastHouseStats
      ? landCountByHouse[h]
      : game.getTotalControlledLandRegions(house);
    const totalUnits = useFastHouseStats
      ? unitCountByHouse[h]
      : game.world.getUnitsOfHouse(house).length;

    globalObs[g++] = safeFloat(vp / 7);
    globalObs[g++] = safeFloat(landRegions / 15);
    globalObs[g++] = safeFloat(house.supplyLevel / 6);
    globalObs[g++] = safeFloat(house.powerTokens / 20);
    globalObs[g++] = safeFloat(game.ironThroneTrack.indexOf(house) / P);
    globalObs[g++] = safeFloat(game.fiefdomsTrack.indexOf(house) / P);
    globalObs[g++] = safeFloat(game.kingsCourtTrack.indexOf(house) / P);
    globalObs[g++] = safeFloat(game.getAllowedCountOfStarredOrders(house) / 3);
    globalObs[g++] = safeFloat(totalUnits / 15);

    const canonicalCardIds = metadata.houseCardIdsByHouse[hid] ?? [];
    for (let c = 0; c < NUM_HOUSE_CARDS; c++) {
      let available = 0;
      if (c < canonicalCardIds.length) {
        const card = house.houseCards.tryGet(canonicalCardIds[c], null);
        if (card && card.state === HouseCardState.AVAILABLE) {
          available = 1;
        }
      }
      globalObs[g++] = available;
    }
  }

  // Westeros deck discard fractions (3 dims: Decks I/II/III)
  for (let d = 0; d < 3; d++) {
    const deck = game.westerosDecks[d];
    if (deck && deck.length > 0) {
      let discarded = 0;
      for (const wc of deck) {
        if (wc.discarded) discarded++;
      }
      globalObs[g++] = safeFloat(discarded / deck.length);
    } else {
      globalObs[g++] = 0;
    }
  }

  if (encoderVersion === 2) {
    // Public Westeros Deck remaining card counts (10 dims) + roundsRemaining (1 dim)
    const deck0 = game.westerosDecks[0] ?? [];
    let musteringLeft = 0;
    let supplyLeft = 0;
    let winterIsComingD0Left = 0;
    let remainingCardsD0 = 0;
    let remainingWildlingIconsAllDecks = 0;

    for (const wc of deck0) {
      if (wc.discarded) continue;
      remainingCardsD0++;
      if (wc.type.id === "mustering") musteringLeft++;
      else if (wc.type.id === "supply") supplyLeft++;
      else if (wc.type.id === "winter-is-coming") winterIsComingD0Left++;
      if (wc.type.wildlingStrength > 0) remainingWildlingIconsAllDecks++;
    }

    const deck1 = game.westerosDecks[1] ?? [];
    let clashOfKingsLeft = 0;
    let gameOfThronesLeft = 0;
    let darkWingsLeft = 0;
    for (const wc of deck1) {
      if (wc.discarded) continue;
      if (wc.type.id === "clash-of-kings") clashOfKingsLeft++;
      else if (wc.type.id === "game-of-thrones") gameOfThronesLeft++;
      else if (wc.type.id === "dark-wings-dark-words") darkWingsLeft++;
      if (wc.type.wildlingStrength > 0) remainingWildlingIconsAllDecks++;
    }

    const deck2 = game.westerosDecks[2] ?? [];
    let wildlingsAttackLeft = 0;
    let restrictionCardsLeft = 0;
    for (const wc of deck2) {
      if (wc.discarded) continue;
      if (wc.type.id === "wildlings-attack") wildlingsAttackLeft++;
      else if (RESTRICTION_WESTEROS_CARD_IDS.has(wc.type.id)) restrictionCardsLeft++;
      if (wc.type.wildlingStrength > 0) remainingWildlingIconsAllDecks++;
    }

    globalObs[g++] = safeFloat(musteringLeft / 3);
    globalObs[g++] = safeFloat(supplyLeft / 3);
    globalObs[g++] = safeFloat(winterIsComingD0Left / 1);
    globalObs[g++] = safeFloat(remainingCardsD0 / 10);
    globalObs[g++] = safeFloat(clashOfKingsLeft / 3);
    globalObs[g++] = safeFloat(gameOfThronesLeft / 3);
    globalObs[g++] = safeFloat(darkWingsLeft / 2);
    globalObs[g++] = safeFloat(wildlingsAttackLeft / 3);
    globalObs[g++] = safeFloat(restrictionCardsLeft / 7);
    globalObs[g++] = safeFloat(remainingWildlingIconsAllDecks / 12);
    globalObs[g++] = safeFloat(Math.max(0, game.maxTurns - game.turn) / 10);

    // Per-house economy & supply headroom (P * 6 dims)
    for (let h = 0; h < P; h++) {
      const house = game.houses.get(metadata.houseIds[h]);
      const availFoot = useFastHouseStats
        ? game.getUnitLimitOfType(house, footman) - footCountByHouse![h]
        : game.getAvailableUnitsOfType(house, footman);
      const availKnight = useFastHouseStats
        ? game.getUnitLimitOfType(house, knight) - knightCountByHouse![h]
        : game.getAvailableUnitsOfType(house, knight);
      const availSiege = useFastHouseStats
        ? game.getUnitLimitOfType(house, siegeEngine) - siegeCountByHouse![h]
        : game.getAvailableUnitsOfType(house, siegeEngine);
      const availShip = useFastHouseStats
        ? game.getUnitLimitOfType(house, ship) - shipCountByHouse![h]
        : game.getAvailableUnitsOfType(house, ship);

      globalObs[g++] = safeFloat(availFoot / 10);
      globalObs[g++] = safeFloat(availKnight / 5);
      globalObs[g++] = safeFloat(availSiege / 2);
      globalObs[g++] = safeFloat(availShip / 6);

      const supplySlots =
        game.supplyRestrictions[
          Math.max(0, Math.min(house.supplyLevel, game.supplyRestrictions.length - 1))
        ] ?? [];
      const currentArmies = armyCountByHouse![h];
      const freeArmySlots = Math.max(0, supplySlots.length - currentArmies) / 5.0;
      const maxAllowedArmySize = (supplySlots[0] ?? 2) / 4.0;

      globalObs[g++] = safeFloat(freeArmySlots);
      globalObs[g++] = safeFloat(maxAllowedArmySize);
    }
  }

  if (g !== globalFeatDim) {
    throw new Error(`globalFeatDim mismatch: wrote ${g}, expected ${globalFeatDim}`);
  }

  return { regionObs, globalObs };
}

export { HOUSE_STATS_DIM };
