/**
 * Unified semantic discrete action space for Swords & Ravens (AGoT 2nd Ed) micro-step RL.
 *
 * Layout (actionDim = numRegions + 55):
 *   [0 .. 14]                 (15) : ORDER(idx)       orderId = idx + 1 (orderIds 1..15)
 *   [15 .. 15+R-1]             (R) : REGION(idx)      canonical sorted non-blocked region index
 *   [15+R .. 15+R+6]           (7) : HOUSE_CARD(slot) canonical 0..6 sorted card index of relevant house
 *   [15+R+7 .. 15+R+27]       (21) : BID(amount)      0..20 power tokens
 *   [15+R+28 .. 15+R+33]       (6) : CHOICE(idx)      multi-purpose discrete choice 0..5
 *   [15+R+34 .. 15+R+38]       (5) : UNIT_ACTION(idx) mustering / unit-type disambiguation
 *   [15+R+39]                  (1) : SKIP_OR_DONE     skip / stay / finish staging
 */

export enum MicroPhase {
  PLACE_ORDER = 0,
  RAVEN_MODE = 1,
  RAVEN_PICK_REGION = 2,
  RAVEN_PICK_ORDER = 3,
  SEE_TOP_WILDLING = 4,
  RAID_PICK_ORIGIN = 5,
  RAID_PICK_TARGET = 6,
  MARCH_PICK_ORIGIN = 7,
  MARCH_ASSIGN_UNIT = 8,
  MARCH_LEAVE_PT = 9,
  DECLARE_SUPPORT = 10,
  CHOOSE_HOUSE_CARD = 11,
  USE_VSB = 12,
  CP_PICK_REGION = 13,
  CP_CHOOSE_MODE = 14,
  MUSTER_PICK_ORIGIN = 15,
  MUSTER_ACTION = 16,
  BID = 17,
  RESOLVE_TIES = 18,
  RECONCILE_PICK_REGION = 19,
  RECONCILE_PICK_UNIT_TYPE = 20,
  SIMPLE_CHOICE = 21,
  SELECT_REGION = 22,
  SELECT_UNITS_PICK_REGION = 23,
  SELECT_UNITS_PICK_TYPE = 24,
  SELECT_HOUSE_CARD = 25,
  SELECT_ORDERS = 26,
  SELECT_WESTEROS_CARD = 27,
  DISTRIBUTE_PT = 28
}

export const NUM_MICRO_PHASES = 29;
export const NUM_ORDERS = 15;
export const NUM_HOUSE_CARDS = 7;
export const MAX_BID_AMOUNT = 20;
export const NUM_BIDS = MAX_BID_AMOUNT + 1; // 21 (0..20)
export const NUM_CHOICES = 6;
export const NUM_UNIT_ACTIONS = 5;
export const ACTION_SPACE_OVERHEAD =
  NUM_ORDERS + NUM_HOUSE_CARDS + NUM_BIDS + NUM_CHOICES + NUM_UNIT_ACTIONS + 1; // 55

export const enum RavenModeChoice {
  SKIP = 0,
  WILDLING = 1,
  REPLACE = 2
}

export const enum DeclareSupportChoice {
  NONE = 0,
  ATTACKER = 1,
  DEFENDER = 2
}

export const enum UseVsbChoice {
  NO = 0,
  YES = 1
}

export const enum SeeTopWildlingChoice {
  TOP = 0,
  BOTTOM = 1
}

export const enum MarchLeavePtChoice {
  NO = 0,
  YES = 1
}

export const enum CpModeChoice {
  GAIN_PT = 0,
  MUSTER = 1
}

export const enum MusterUnitAction {
  FOOTMAN = 0,
  KNIGHT = 1,
  SIEGE = 2,
  UPGRADE_KNIGHT = 3,
  UPGRADE_SIEGE = 4
}

export const enum SelectUnitTypeAction {
  FOOTMAN = 0,
  KNIGHT = 1,
  SIEGE = 2,
  SHIP = 3,
  WOUNDED_FIRST = 4
}

export interface ActionOffsets {
  numRegions: number;
  orderOffset: number;
  regionOffset: number;
  houseCardOffset: number;
  bidOffset: number;
  choiceOffset: number;
  unitActionOffset: number;
  skipOrDoneIdx: number;
  actionDim: number;
}

export type DecodedAction =
  | { type: "order"; idx: number; orderId: number }
  | { type: "region"; regionIdx: number }
  | { type: "houseCard"; slot: number }
  | { type: "bid"; amount: number }
  | { type: "choice"; idx: number }
  | { type: "unitAction"; idx: number }
  | { type: "skipOrDone" };

export function getActionDim(numRegions: number): number {
  return numRegions + ACTION_SPACE_OVERHEAD;
}

export function getActionOffsets(numRegions: number): ActionOffsets {
  const orderOffset = 0;
  const regionOffset = NUM_ORDERS;
  const houseCardOffset = regionOffset + numRegions;
  const bidOffset = houseCardOffset + NUM_HOUSE_CARDS;
  const choiceOffset = bidOffset + NUM_BIDS;
  const unitActionOffset = choiceOffset + NUM_CHOICES;
  const skipOrDoneIdx = unitActionOffset + NUM_UNIT_ACTIONS;
  const actionDim = skipOrDoneIdx + 1;

  return {
    numRegions,
    orderOffset,
    regionOffset,
    houseCardOffset,
    bidOffset,
    choiceOffset,
    unitActionOffset,
    skipOrDoneIdx,
    actionDim
  };
}

export function orderAction(orderId: number): number {
  if (orderId < 1 || orderId > NUM_ORDERS) {
    throw new Error(`Invalid orderId=${orderId}; expected 1..${NUM_ORDERS}`);
  }
  return orderId - 1;
}

export function regionAction(numRegions: number, regionIdx: number): number {
  if (regionIdx < 0 || regionIdx >= numRegions) {
    throw new Error(`Invalid regionIdx=${regionIdx} for numRegions=${numRegions}`);
  }
  return NUM_ORDERS + regionIdx;
}

export function houseCardAction(numRegions: number, slot: number): number {
  if (slot < 0 || slot >= NUM_HOUSE_CARDS) {
    throw new Error(`Invalid houseCard slot=${slot}; expected 0..${NUM_HOUSE_CARDS - 1}`);
  }
  return NUM_ORDERS + numRegions + slot;
}

export function bidAction(numRegions: number, amount: number): number {
  if (amount < 0 || amount > MAX_BID_AMOUNT) {
    throw new Error(`Invalid bid amount=${amount}; expected 0..${MAX_BID_AMOUNT}`);
  }
  return NUM_ORDERS + numRegions + NUM_HOUSE_CARDS + amount;
}

export function choiceAction(numRegions: number, idx: number): number {
  if (idx < 0 || idx >= NUM_CHOICES) {
    throw new Error(`Invalid choice idx=${idx}; expected 0..${NUM_CHOICES - 1}`);
  }
  return NUM_ORDERS + numRegions + NUM_HOUSE_CARDS + NUM_BIDS + idx;
}

export function unitAction(numRegions: number, idx: number): number {
  if (idx < 0 || idx >= NUM_UNIT_ACTIONS) {
    throw new Error(`Invalid unitAction idx=${idx}; expected 0..${NUM_UNIT_ACTIONS - 1}`);
  }
  return NUM_ORDERS + numRegions + NUM_HOUSE_CARDS + NUM_BIDS + NUM_CHOICES + idx;
}

export function skipOrDoneAction(numRegions: number): number {
  return NUM_ORDERS + numRegions + NUM_HOUSE_CARDS + NUM_BIDS + NUM_CHOICES + NUM_UNIT_ACTIONS;
}

export function decodeAction(numRegions: number, action: number): DecodedAction {
  const offsets = getActionOffsets(numRegions);
  if (!Number.isInteger(action) || action < 0 || action >= offsets.actionDim) {
    throw new Error(`Action ${action} out of bounds [0, ${offsets.actionDim})`);
  }

  if (action < offsets.regionOffset) {
    const idx = action - offsets.orderOffset;
    return { type: "order", idx, orderId: idx + 1 };
  }
  if (action < offsets.houseCardOffset) {
    return { type: "region", regionIdx: action - offsets.regionOffset };
  }
  if (action < offsets.bidOffset) {
    return { type: "houseCard", slot: action - offsets.houseCardOffset };
  }
  if (action < offsets.choiceOffset) {
    return { type: "bid", amount: action - offsets.bidOffset };
  }
  if (action < offsets.unitActionOffset) {
    return { type: "choice", idx: action - offsets.choiceOffset };
  }
  if (action < offsets.skipOrDoneIdx) {
    return { type: "unitAction", idx: action - offsets.unitActionOffset };
  }
  return { type: "skipOrDone" };
}

export function formatAction(
  numRegions: number,
  action: number,
  regionIds?: readonly string[]
): string {
  const decoded = decodeAction(numRegions, action);
  switch (decoded.type) {
    case "order":
      return `ORDER(${decoded.orderId})`;
    case "region":
      return regionIds
        ? `REGION(${decoded.regionIdx}:${regionIds[decoded.regionIdx]})`
        : `REGION(${decoded.regionIdx})`;
    case "houseCard":
      return `HOUSE_CARD(${decoded.slot})`;
    case "bid":
      return `BID(${decoded.amount})`;
    case "choice":
      return `CHOICE(${decoded.idx})`;
    case "unitAction":
      return `UNIT_ACTION(${decoded.idx})`;
    case "skipOrDone":
      return "SKIP_OR_DONE";
  }
}
