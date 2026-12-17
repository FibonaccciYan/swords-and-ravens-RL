import EntireGame from "../src/common/EntireGame";
import User from "../src/server/User";
import { ClientMessage } from "../src/messages/ClientMessage";
import BetterMap from "../src/utils/BetterMap";
import Region from "../src/common/ingame-game-state/game-data-structure/Region";
import Unit from "../src/common/ingame-game-state/game-data-structure/Unit";
import House from "../src/common/ingame-game-state/game-data-structure/House";
import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ReplaceOrderGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/replace-order-game-state/ReplaceOrderGameState";
import SeeTopWildlingCardGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/see-top-wildling-card-game-state/SeeTopWildlingCardGameState";
import ResolveSingleRaidOrderGameState from "../src/common/ingame-game-state/action-game-state/resolve-raid-order-game-state/resolve-single-raid-order-game-state/ResolveSingleRaidOrderGameState";
import ResolveSingleMarchOrderGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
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
import PlayerReconcileArmiesGameState from "../src/common/ingame-game-state/westeros-game-state/reconcile-armies-game-state/player-reconcile-armies-game-state/PlayerReconcileArmiesGameState";
import SimpleChoiceGameState from "../src/common/ingame-game-state/simple-choice-game-state/SimpleChoiceGameState";
import SelectRegionGameState from "../src/common/ingame-game-state/select-region-game-state/SelectRegionGameState";
import SelectUnitsGameState from "../src/common/ingame-game-state/select-units-game-state/SelectUnitsGameState";
import SelectHouseCardGameState from "../src/common/ingame-game-state/select-house-card-game-state/SelectHouseCardGameState";
import SelectOrdersGameState from "../src/common/ingame-game-state/select-orders-game-state/SelectOrdersGameState";
import SelectWesterosCardGameState from "../src/common/ingame-game-state/select-westeros-card-game-state/SelectWesterosCardGameState";
import DistributePowerTokensGameState from "../src/common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/distribute-power-tokens-game-state/DistributePowerTokensGameState";
import ConsolidatePowerOrderType from "../src/common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";

function randInt(rng: () => number, maxExclusive: number): number {
  return Math.floor(rng() * maxExclusive);
}

function pickOne<T>(arr: readonly T[], rng: () => number): T {
  return arr[randInt(rng, arr.length)];
}

function shuffleArray<T>(arr: readonly T[], rng: () => number): T[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = randInt(rng, i + 1);
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/**
 * Generates a 100% legal random ClientMessage for the given waited user at the current leaf GameState.
 * Covers all base-game (3P–6P) leaf states.
 */
export function pickRandomLegalAction(
  entireGame: EntireGame,
  user: User,
  rng: () => number
): ClientMessage {
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    throw new Error("pickRandomLegalAction called outside IngameGameState");
  }

  const player = ingame.players.get(user);
  const myHouse = player.house;
  const leaf = entireGame.leafState;

  // 1. Planning Phase: PlaceOrdersGameState (places one order per step, then ready)
  if (leaf instanceof PlaceOrdersGameState) {
    if (leaf.canReady(player).status) {
      return { type: "ready" };
    }

    const possibleRegions = leaf.getPossibleRegionsForOrders(myHouse);
    const unfilledRegions = possibleRegions.filter((r) => !leaf.placedOrders.has(r));
    const availableOrders = leaf.getAvailableOrders(myHouse);
    const restrictions = leaf.planningGameState.planningRestrictions;

    if (unfilledRegions.length === 0 || availableOrders.length === 0) {
      return { type: "ready" };
    }

    const region = pickOne(unfilledRegions, rng);
    const nonRestricted = availableOrders.filter(
      (o) => !ingame.game.isOrderRestricted(region, o, restrictions, true)
    );
    const candidateOrders = nonRestricted.length > 0 ? nonRestricted : availableOrders;
    const chosenOrder = pickOne(candidateOrders, rng);

    return {
      type: "place-order",
      regionId: region.id,
      orderId: chosenOrder.id
    };
  }

  // 2. Messenger Raven: ReplaceOrderGameState
  if (leaf instanceof ReplaceOrderGameState) {
    const roll = rng();
    if (roll < 0.35) {
      return { type: "skip-replace-order" };
    }
    if (roll < 0.65) {
      return { type: "choose-see-top-wildling-card" };
    }
    const candidates = leaf.actionGameState
      .getOrdersOfHouse(myHouse)
      .map(([region]) => ({ region, replacements: leaf.getAvailableOrders(region) }))
      .filter((entry) => entry.replacements.length > 0);
    if (candidates.length === 0) {
      return { type: "skip-replace-order" };
    }
    const picked = pickOne(candidates, rng);
    const newOrder = pickOne(picked.replacements, rng);
    return {
      type: "replace-order",
      regionId: picked.region.id,
      orderId: newOrder.id
    };
  }

  // 3. Messenger Raven: SeeTopWildlingCardGameState
  if (leaf instanceof SeeTopWildlingCardGameState) {
    return {
      type: "choose-top-wildling-card-action",
      action: rng() < 0.5 ? 0 : 1
    };
  }

  // 4. Raid Phase: ResolveSingleRaidOrderGameState
  if (leaf instanceof ResolveSingleRaidOrderGameState) {
    const raidOrders = leaf.resolveRaidOrderGameState.getRegionsWithRaidOrderOfHouse(leaf.house);
    const [orderRegion, orderType] = pickOne(raidOrders, rng);
    const targets = leaf.getRaidableRegions(orderRegion, orderType);
    const targetRegion = targets.length > 0 && rng() < 0.85 ? pickOne(targets, rng) : null;
    return {
      type: "resolve-raid",
      orderRegionId: orderRegion.id,
      targetRegionId: targetRegion ? targetRegion.id : null
    };
  }

  // 5. March Phase: ResolveSingleMarchOrderGameState
  if (leaf instanceof ResolveSingleMarchOrderGameState) {
    const marchRegions = leaf.getRegionsWithMarchOrder();
    const startRegion = pickOne(marchRegions, rng);
    const validUnits = shuffleArray(leaf.getValidMarchUnits(startRegion), rng);

    const movesMap = new BetterMap<Region, Unit[]>();

    // Iteratively assign each unit to a valid target (or keep it stationary)
    for (const unit of validUnits) {
      // 25% chance to leave unit behind so bot exercises splitting & staying
      if (rng() < 0.25) {
        continue;
      }
      const currentMoves: [Region, Unit[]][] = movesMap.entries.map(([r, us]) => [r, [...us]]);
      const validTargets = leaf.getValidTargetRegions(startRegion, currentMoves, [unit]);
      if (validTargets.length === 0) {
        continue;
      }
      const target = pickOne(validTargets, rng);
      const existing = movesMap.tryGet(target, null);
      if (existing) {
        existing.push(unit);
      } else {
        movesMap.set(target, [unit]);
      }
    }

    let moves: [Region, Unit[]][] = movesMap.entries;
    if (!leaf.areValidMoves(startRegion, moves)) {
      moves = [];
    }

    const canLeavePt = leaf.canLeavePowerToken(startRegion, new BetterMap(moves)).success;
    const leavePowerToken = canLeavePt && rng() < 0.5;

    return {
      type: "resolve-march-order",
      startingRegionId: startRegion.id,
      moves: moves.map(([r, us]) => [r.id, us.map((u) => u.id)]),
      leavePowerToken
    };
  }

  // 6. Combat: DeclareSupportGameState
  if (leaf instanceof DeclareSupportGameState) {
    const combat = leaf.combatGameState;
    const options: (House | null)[] = [combat.attacker, combat.defender, null];
    const chosen = pickOne(options, rng);
    return {
      type: "declare-support",
      supportedHouseId: chosen ? chosen.id : null
    };
  }

  // 7. Combat: ChooseHouseCardGameState
  if (leaf instanceof ChooseHouseCardGameState) {
    const combat = leaf.combatGameState;
    const commandedHouse = combat.getCommandedHouseInCombat(myHouse);
    const cards = leaf.getChoosableCards(commandedHouse);
    const chosen = pickOne(cards, rng);
    return {
      type: "choose-house-card",
      houseCardId: chosen.id,
      dontSkipVsbQuestion: false
    };
  }

  // 8. Combat: UseValyrianSteelBladeGameState
  if (leaf instanceof UseValyrianSteelBladeGameState) {
    return {
      type: "use-valyrian-steel-blade",
      use: rng() < 0.5
    };
  }

  // 9. Consolidate Power: ResolveSingleConsolidatePowerGameState
  if (leaf instanceof ResolveSingleConsolidatePowerGameState) {
    const available = leaf.parentGameState.getAvailableOrdersOfHouse(leaf.house).entries;
    const [region, orderType] = pickOne(available, rng);
    const canMuster =
      orderType instanceof ConsolidatePowerOrderType && orderType.starred && region.hasStructure;

    if (canMuster && rng() < 0.65) {
      return {
        type: "resolve-consolidate-power-choice",
        region: region.id,
        musterUnits: true
      };
    }

    return {
      type: "resolve-consolidate-power-choice",
      region: region.id,
      gainPowerTokens: true
    };
  }

  // 10. Mustering: PlayerMusteringGameState
  if (leaf instanceof PlayerMusteringGameState) {
    const singleRegionOnly =
      leaf.type === PlayerMusteringType.STARRED_CONSOLIDATE_POWER ||
      leaf.type === PlayerMusteringType.THE_HORDE_DESCENDS_WILDLING_CARD ||
      leaf.type === PlayerMusteringType.DEFENSE_MUSTER_ORDER;

    const musterings = new BetterMap<Region, Mustering[]>();
    const candidateOrigins = shuffleArray(leaf.regions, rng);

    for (const orig of candidateOrigins) {
      if (singleRegionOnly && musterings.size >= 1) {
        break;
      }

      // Greedily pick random valid mustering rules until points run out or bot stops
      for (let attempt = 0; attempt < 4; attempt++) {
        const ruleGroups = leaf.getValidMusteringRules(orig, musterings);
        const flatRules: Mustering[] = [];
        for (const group of ruleGroups) {
          for (const rule of group.rules) {
            flatRules.push({
              from: rule.from,
              region: group.region,
              to: rule.to
            });
          }
        }
        if (flatRules.length === 0) {
          break;
        }
        // Small chance to stop early
        if (rng() < 0.1) {
          break;
        }
        const chosenRule = pickOne(flatRules, rng);
        const existing = musterings.tryGet(orig, null);
        if (existing) {
          existing.push(chosenRule);
        } else {
          musterings.set(orig, [chosenRule]);
        }

        // Guard against any edge-case invalidity
        if (!leaf.isMusteringValid(musterings)) {
          const list = musterings.get(orig);
          list.pop();
          if (list.length === 0) {
            musterings.delete(orig);
          }
          break;
        }
      }
    }

    if (!leaf.isMusteringValid(musterings)) {
      musterings.clear();
    }

    return {
      type: "muster",
      units: musterings.entries.map(([orig, recs]) => [
        orig.id,
        recs.map((m) => ({
          from: m.from ? m.from.id : null,
          to: m.to.id,
          region: m.region.id
        }))
      ])
    };
  }

  // 11. Bidding: BiddingGameState
  if (leaf instanceof BiddingGameState) {
    const maxBid = myHouse.powerTokens;
    const bid = maxBid > 0 ? randInt(rng, maxBid + 1) : 0;
    return {
      type: "bid",
      powerTokens: bid
    };
  }

  // 12. Clash of Kings Tie Resolution: ResolveTiesGameState
  if (leaf instanceof ResolveTiesGameState) {
    const resolvedTies = leaf.getTiesToResolve().map((tie) =>
      shuffleArray(tie.houses, rng).map((h) => h.id)
    );
    return {
      type: "resolve-ties",
      resolvedTies
    };
  }

  // 13. Supply Reconciliation: PlayerReconcileArmiesGameState
  if (leaf instanceof PlayerReconcileArmiesGameState) {
    const removed = new BetterMap<Region, Unit[]>();

    // Collect removable units from armies (regions with >= 2 units)
    const addRandomRemoval = (): boolean => {
      const candidates: { region: Region; unit: Unit }[] = [];
      for (const r of ingame.world.regions.values) {
        if (r.getController() !== leaf.house) continue;
        const alreadyRemoved = removed.tryGet(r, []);
        const remainingCount = r.units.size - alreadyRemoved.length;
        if (remainingCount <= 1) continue;
        for (const u of r.units.values) {
          if (!alreadyRemoved.includes(u)) {
            candidates.push({ region: r, unit: u });
          }
        }
      }
      if (candidates.length === 0) return false;
      const picked = pickOne(candidates, rng);
      const list = removed.tryGet(picked.region, null);
      if (list) {
        list.push(picked.unit);
      } else {
        removed.set(picked.region, [picked.unit]);
      }
      return true;
    };

    while (!leaf.isEnoughToReconcile(removed)) {
      if (!addRandomRemoval()) {
        break;
      }
    }

    // Prune redundant removals so isTooMuchReconciled(removed) is guaranteed false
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

    return {
      type: "reconcile-armies",
      unitsToRemove: removed.entries.map(([r, us]) => [r.id, us.map((u) => u.id)])
    };
  }

  // 14. SimpleChoiceGameState (Westeros choices, TakeControlOfEnemyPort, CallForSupport, etc.)
  if (leaf instanceof SimpleChoiceGameState) {
    return {
      type: "choose-choice",
      choice: randInt(rng, leaf.choices.length)
    };
  }

  // 15. SelectRegionGameState (Retreat destination, Robb Stark, etc.)
  if (leaf instanceof SelectRegionGameState) {
    const chosen = pickOne(leaf.regions, rng);
    return {
      type: "select-region",
      region: chosen.id
    };
  }

  // 16. SelectUnitsGameState (Casualties, Wildling losses, Mace Tyrell, etc.)
  if (leaf instanceof SelectUnitsGameState) {
    if (leaf.canBeSkipped && rng() < 0.2) {
      return {
        type: "select-units",
        units: []
      };
    }

    let pool: Unit[] = leaf.possibleUnits;
    if (leaf.selectedUnitsMustBeOfSameRegion) {
      const byRegion = new Map<Region, Unit[]>();
      for (const u of leaf.possibleUnits) {
        const list = byRegion.get(u.region);
        if (list) list.push(u);
        else byRegion.set(u.region, [u]);
      }
      const eligibleGroups = Array.from(byRegion.values()).filter(
        (list) => list.length >= leaf.count
      );
      pool = eligibleGroups.length > 0 ? pickOne(eligibleGroups, rng) : leaf.possibleUnits;
    }

    const picked = shuffleArray(pool, rng).slice(0, leaf.count);
    const grouped = new Map<string, number[]>();
    for (const u of picked) {
      const list = grouped.get(u.region.id);
      if (list) list.push(u.id);
      else grouped.set(u.region.id, [u.id]);
    }

    return {
      type: "select-units",
      units: Array.from(grouped.entries())
    };
  }

  // 17. SelectHouseCardGameState (Tyrion, Patchface, etc.)
  if (leaf instanceof SelectHouseCardGameState) {
    const chosen = pickOne(leaf.houseCards, rng);
    return {
      type: "select-house-card",
      houseCard: chosen.id
    };
  }

  // 18. SelectOrdersGameState (Cersei, Queen of Thorns, etc.)
  if (leaf instanceof SelectOrdersGameState) {
    const picked = shuffleArray(leaf.possibleRegions, rng).slice(0, leaf.count);
    return {
      type: "select-orders",
      regions: picked.map((r) => r.id)
    };
  }

  // 19. SelectWesterosCardGameState
  if (leaf instanceof SelectWesterosCardGameState) {
    const chosen = pickOne(leaf.selectableCards, rng);
    return {
      type: "select-westeros-card",
      westerosCardId: chosen.id,
      deckId: leaf.deckId
    };
  }

  // 20. DistributePowerTokensGameState
  if (leaf instanceof DistributePowerTokensGameState) {
    return {
      type: "distribute-power-tokens",
      powerTokensForHouses: []
    };
  }

  throw new Error(`Unhandled leaf GameState: ${leaf.constructor.name}`);
}
