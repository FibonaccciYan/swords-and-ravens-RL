// Always import microStepEnv first so headlessEnv initializes window timers and EntireGame import order
import { AgotMicroStepEnv, EnvFastSnapshot, MicroStepResult } from "./microStepEnv";
import { createPrng } from "./headlessEnv";
import { performance } from "perf_hooks";

import PlaceOrdersGameState from "../src/common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import SeeTopWildlingCardGameState from "../src/common/ingame-game-state/action-game-state/use-raven-game-state/see-top-wildling-card-game-state/SeeTopWildlingCardGameState";
import BiddingGameState from "../src/common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ChooseHouseCardGameState from "../src/common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";

export type EvalBatchFn = (reqs: LeafEvalInput[]) => Promise<LeafEvalOutput[]>;

export interface MctsConfig {
  sims: number;
  cPuct: number;
  maxDepth: number;
  leafBatch: number;
  temperature: number;
  dirichletAlpha: number;
  dirichletEps: number;
  fpuReduction: number;
  seed?: number;
}

export interface LookaheadConfig {
  topK: number;
  horizon: number;
  rolloutsPerAction: number;
  simRolloutsOnHidden: number;
  piklTemp: number;
  rolloutSampleTemp: number;
  temperature: number;
  useCrn?: boolean;
  useCombatSolver?: boolean;
  seed?: number;
}

export interface LeafEvalInput {
  regionObs: Float32Array;
  globalObs: Float32Array;
  actionMask: Uint8Array;
}

export interface LeafEvalOutput {
  priors: Float32Array;
  values: Float32Array;
}

export interface MctsNode {
  actingPlayer: number;
  legalActions: number[];
  priors: Float32Array;
  N: Int32Array;
  W: Float64Array;
  virtualLoss: Int32Array;
  totalVisits: number;
  parentValue: Float32Array;
  children: Map<number, MctsNode>;
  expanded: boolean;
  isTerminal?: boolean;
  terminalRewards?: Float32Array;
}

export interface MctsResult {
  bestAction: number;
  piMcts: Float32Array;
  rootQ: number[];
  totalSims: number;
  avgDepth: number;
  elapsedMs: number;
}

interface PathStep {
  node: MctsNode;
  actionIdx: number;
}

interface PendingLeaf {
  evalInput: LeafEvalInput;
  path: PathStep[];
  nodeToExpand: MctsNode | null;
  depth: number;
}

interface DeferredBackup {
  path: PathStep[];
  evalIdx: number;
}

function fisherYatesRange<T>(arr: T[], startIdx: number, endExclusive: number, rng: () => number): void {
  for (let i = endExclusive - 1; i > startIdx; i--) {
    const j = startIdx + Math.floor(rng() * (i - startIdx + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/**
 * Strict Fog-of-War determinization for a cloned simulation environment from rootHouseId's perspective.
 * Shuffles hidden future decks and clears hidden opponent commitments (face-down orders, secret bids,
 * secret combat house cards) so MCTS simulations predict opponent responses via P_theta instead of peeking.
 */
export function determinizeForHouse(
  simEnv: AgotMicroStepEnv,
  rootHouseId: string,
  rng: () => number
): void {
  const entireGame = simEnv.getEntireGame();
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    return;
  }

  const game = ingame.game;
  const rootHouse = game.houses.get(rootHouseId);
  const rootPlayer = ingame.safeGetControllerOfHouse(rootHouse);
  const rootHouseIdx = simEnv.spec.houseIdToIdx.get(rootHouseId);
  const leaf = entireGame.leafState;

  const isOwnedByRoot = (house: { id: string } | null): boolean => {
    if (!house) return false;
    if (house === rootHouse) return true;
    if (rootPlayer !== null) {
      const hObj = game.houses.get(house.id);
      return ingame.isVassalHouse(hObj) && ingame.isVassalControlledByPlayer(hObj, rootPlayer);
    }
    return false;
  };

  // 1. Westeros Decks 0..2: shuffle only undiscarded cards (respecting public remaining counts)
  const deckCount = Math.min(3, game.westerosDecks.length);
  const revealedOffset = Math.max(0, game.revealedWesterosCards);
  for (let d = 0; d < deckCount; d++) {
    const deck = game.westerosDecks[d];
    const undiscardedIndices: number[] = [];
    for (let i = revealedOffset; i < deck.length; i++) {
      if (!deck[i].discarded) {
        undiscardedIndices.push(i);
      }
    }
    for (let k = undiscardedIndices.length - 1; k > 0; k--) {
      const j = Math.floor(rng() * (k + 1));
      const idxA = undiscardedIndices[k];
      const idxB = undiscardedIndices[j];
      const tmp = deck[idxA];
      deck[idxA] = deck[idxB];
      deck[idxB] = tmp;
    }
  }

  // 2. Wildling Deck: keep index 0 fixed if rootHouse is peeking or already knows next wildling card
  const knowsTopWildling =
    (leaf instanceof SeeTopWildlingCardGameState && leaf.ravenHolder === rootHouse) ||
    rootHouse.knowsNextWildlingCard;
  if (knowsTopWildling && game.wildlingDeck.length > 0) {
    // On client-mirrored EntireGame, ensure the known top wildling card sits at index 0 before shuffling 1..end
    const knownCardId =
      leaf instanceof SeeTopWildlingCardGameState && leaf.topWildlingCard
        ? leaf.topWildlingCard.id
        : game.clientNextWildlingCardId;
    if (knownCardId != null && game.wildlingDeck[0].id !== knownCardId) {
      const idx = game.wildlingDeck.findIndex((c) => c.id === knownCardId);
      if (idx > 0) {
        const tmp = game.wildlingDeck[0];
        game.wildlingDeck[0] = game.wildlingDeck[idx];
        game.wildlingDeck[idx] = tmp;
      }
    }
  }
  const wildlingStart = knowsTopWildling ? 1 : 0;
  if (game.wildlingDeck.length - wildlingStart > 1) {
    fisherYatesRange(game.wildlingDeck, wildlingStart, game.wildlingDeck.length, rng);
  }

  // 3. PlaceOrdersGameState: clear enemy placed orders and enemy ready flags
  if (leaf instanceof PlaceOrdersGameState) {
    for (const [region] of [...leaf.placedOrders.entries]) {
      const ctrl = region.getController();
      if (!isOwnedByRoot(ctrl)) {
        leaf.placedOrders.delete(region);
      }
    }
    leaf.readyHouses = leaf.readyHouses.filter((h) => isOwnedByRoot(h));
  }

  // 4. BiddingGameState: delete enemy bids (keep rootHouse's bid if present)
  if (leaf instanceof BiddingGameState) {
    for (const h of [...leaf.bids.keys]) {
      if (!isOwnedByRoot(h)) {
        leaf.bids.delete(h);
      }
    }
  }

  // 5. ChooseHouseCardGameState: reset enemy combat house card selection so enemy picks via P_theta
  if (leaf instanceof ChooseHouseCardGameState) {
    const combat = leaf.combatGameState;
    const rootCommanded = combat.isCommandingHouseInCombat(rootHouse)
      ? combat.getCommandedHouseInCombat(rootHouse)
      : null;
    for (const [h, hcd] of combat.houseCombatDatas.entries) {
      if (!isOwnedByRoot(h) && h !== rootCommanded) {
        if (hcd.houseCardChosen || leaf.houseCards.has(h)) {
          hcd.houseCard = null;
          hcd.houseCardChosen = false;
          leaf.houseCards.delete(h);
        }
      }
    }
  }

  // 6. Action phase face-up orders on board are public knowledge -> kept intact.

  // 7. Re-sync currentStepResult and decision handlers while pinning currentPlayer to rootHouse
  simEnv.resyncCurrentStepResult(rootHouseIdx);
}

function extractLegalActions(actionMask: Uint8Array): number[] {
  const legal: number[] = [];
  for (let i = 0; i < actionMask.length; i++) {
    if (actionMask[i] === 1) {
      legal.push(i);
    }
  }
  return legal;
}

function maskAndNormalizePriors(
  rawPriors: Float32Array,
  legalActions: number[]
): Float32Array {
  const L = legalActions.length;
  const priors = new Float32Array(L);
  if (L === 0) {
    return priors;
  }

  let sum = 0;
  for (let i = 0; i < L; i++) {
    const a = legalActions[i];
    const v = a < rawPriors.length ? rawPriors[a] : 0;
    const clean = Number.isFinite(v) && v > 0 ? v : 0;
    priors[i] = clean;
    sum += clean;
  }

  if (sum > 0 && Number.isFinite(sum)) {
    const inv = 1.0 / sum;
    for (let i = 0; i < L; i++) {
      priors[i] *= inv;
    }
  } else {
    const u = 1.0 / L;
    for (let i = 0; i < L; i++) {
      priors[i] = u;
    }
  }
  return priors;
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function sampleGamma(alpha: number, rng: () => number): number {
  if (alpha <= 0) return 0;
  if (alpha < 1) {
    const u = Math.max(1e-12, rng());
    return sampleGamma(alpha + 1, rng) * Math.pow(u, 1.0 / alpha);
  }
  const d = alpha - 1.0 / 3.0;
  const c = 1.0 / Math.sqrt(9.0 * d);
  for (;;) {
    const x = sampleStandardNormal(rng);
    const v = 1.0 + c * x;
    if (v <= 0) continue;
    const v3 = v * v * v;
    const u = Math.max(1e-12, rng());
    const x2 = x * x;
    if (u < 1.0 - 0.0331 * x2 * x2) {
      return d * v3;
    }
    if (Math.log(u) < 0.5 * x2 + d * (1.0 - v3 + Math.log(v3))) {
      return d * v3;
    }
  }
}

function applyDirichletNoise(
  priors: Float32Array,
  alpha: number,
  eps: number,
  rng: () => number
): void {
  const L = priors.length;
  if (L <= 1 || alpha <= 0 || eps <= 0) return;

  const noise = new Float32Array(L);
  let sum = 0;
  for (let i = 0; i < L; i++) {
    const g = sampleGamma(alpha, rng);
    noise[i] = g;
    sum += g;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    const u = 1.0 / L;
    for (let i = 0; i < L; i++) {
      priors[i] = (1.0 - eps) * priors[i] + eps * u;
    }
    return;
  }

  const inv = 1.0 / sum;
  for (let i = 0; i < L; i++) {
    priors[i] = (1.0 - eps) * priors[i] + eps * (noise[i] * inv);
  }
}

function createUnexpandedNode(
  actingPlayer: number,
  legalActions: number[],
  playerCount: number,
  parentValue?: Float32Array
): MctsNode {
  const L = legalActions.length;
  return {
    actingPlayer,
    legalActions,
    priors: new Float32Array(L),
    N: new Int32Array(L),
    W: new Float64Array(L * playerCount),
    virtualLoss: new Int32Array(L),
    totalVisits: 0,
    parentValue: parentValue ? new Float32Array(parentValue) : new Float32Array(playerCount),
    children: new Map(),
    expanded: false
  };
}

function createTerminalNode(
  terminalRewards: number[],
  playerCount: number
): MctsNode {
  const rewards = new Float32Array(playerCount);
  for (let k = 0; k < playerCount; k++) {
    rewards[k] = terminalRewards[k] ?? 0;
  }
  return {
    actingPlayer: 0,
    legalActions: [],
    priors: new Float32Array(0),
    N: new Int32Array(0),
    W: new Float64Array(0),
    virtualLoss: new Int32Array(0),
    totalVisits: 0,
    parentValue: rewards,
    children: new Map(),
    expanded: true,
    isTerminal: true,
    terminalRewards: rewards
  };
}

function selectActionIdx(
  node: MctsNode,
  cPuct: number,
  fpuReduction: number,
  actionMask?: Uint8Array
): number {
  const L = node.legalActions.length;
  const P = node.parentValue.length;
  const p = node.actingPlayer;

  let sumVL = 0;
  for (let i = 0; i < L; i++) {
    sumVL += node.virtualLoss[i];
  }
  const sqrtParent = Math.sqrt(Math.max(1, node.totalVisits + sumVL));
  const fpuValue = node.parentValue[p] - fpuReduction;

  let bestIdx = -1;
  let bestScore = -Infinity;

  for (let i = 0; i < L; i++) {
    if (actionMask !== undefined && actionMask[node.legalActions[i]] !== 1) {
      continue;
    }
    const vl = node.virtualLoss[i];
    const effN = node.N[i] + vl;
    const q = effN > 0 ? (node.W[i * P + p] - vl * 1.0) / effN : fpuValue;
    const u = (cPuct * node.priors[i] * sqrtParent) / (1 + effN);
    const score = q + u;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  return bestIdx;
}

function backupAndClearVirtualLoss(
  path: PathStep[],
  values: ArrayLike<number>,
  playerCount: number
): void {
  for (let i = 0; i < path.length; i++) {
    const { node, actionIdx } = path[i];
    node.virtualLoss[actionIdx] -= 1;
    node.N[actionIdx] += 1;
    node.totalVisits += 1;
    const base = actionIdx * playerCount;
    for (let k = 0; k < playerCount; k++) {
      node.W[base + k] += values[k];
    }
  }
}

/**
 * Run Fog-of-War-compliant Max^n PUCT MCTS from rootEnv's current micro-step decision.
 * Uses batched async leaf evaluation (`leafBatch` descents per evalBatchFn call) with virtual loss.
 */
export async function runMctsSearch(
  rootEnv: AgotMicroStepEnv,
  config: MctsConfig,
  evalBatchFn: EvalBatchFn
): Promise<MctsResult> {
  const t0 = performance.now();
  const rootStep = rootEnv.getCurrentStepResult();
  if (rootStep.done) {
    throw new Error("runMctsSearch called on terminal MicroStepResult");
  }

  const playerCount = rootEnv.playerCount;
  const actionDim = rootEnv.actionDim;
  const rootLegalActions = extractLegalActions(rootStep.actionMask);

  // Short-circuit immediately when only one legal action exists
  if (rootLegalActions.length <= 1) {
    if (rootLegalActions.length === 0) {
      throw new Error("runMctsSearch called with zero legal actions");
    }
    const soleAction = rootLegalActions[0];
    const piMcts = new Float32Array(actionDim);
    piMcts[soleAction] = 1.0;
    return {
      bestAction: soleAction,
      piMcts,
      rootQ: new Array<number>(playerCount).fill(0),
      totalSims: 0,
      avgDepth: 0,
      elapsedMs: performance.now() - t0
    };
  }

  const baseSeed =
    config.seed !== undefined
      ? config.seed >>> 0
      : ((rootStep.episodeSteps + 1) * 2654435761) >>> 0;
  const rng = createPrng(baseSeed);

  // Evaluate root node once before running simulations
  const rootEvals = await evalBatchFn([
    {
      regionObs: rootStep.regionObs,
      globalObs: rootStep.globalObs,
      actionMask: rootStep.actionMask
    }
  ]);
  if (rootEvals.length !== 1) {
    throw new Error(`Expected 1 root evaluation output, got ${rootEvals.length}`);
  }

  const rootEval = rootEvals[0];
  const rootPriors = maskAndNormalizePriors(rootEval.priors, rootLegalActions);
  if (config.dirichletEps > 0 && config.dirichletAlpha > 0) {
    applyDirichletNoise(rootPriors, config.dirichletAlpha, config.dirichletEps, rng);
  }

  const rootNode = createUnexpandedNode(
    rootStep.currentPlayer,
    rootLegalActions,
    playerCount,
    rootEval.values
  );
  rootNode.priors = rootPriors;
  rootNode.expanded = true;

  const targetSims = Math.max(0, Math.floor(config.sims));
  const leafBatch = Math.max(1, Math.floor(config.leafBatch));
  const maxDepth = Math.max(1, Math.floor(config.maxDepth));
  const rootHouseId = rootEnv.getMetadata().houseIds[rootStep.currentPlayer];

  // Export snapshot once for all simulations in this search
  const rootSnap: EnvFastSnapshot = rootEnv.exportFastSnapshot();

  let simsDone = 0;
  let totalDepthSum = 0;

  while (simsDone < targetSims) {
    const batchK = Math.min(leafBatch, targetSims - simsDone);
    const pendingLeaves: PendingLeaf[] = [];
    const pendingNodeToEvalIdx = new Map<MctsNode, number>();
    const deferredBackups: DeferredBackup[] = [];

    for (let b = 0; b < batchK; b++) {
      const simSeed = Math.floor(rng() * 0xffffffff) >>> 0;
      const simEnv = AgotMicroStepEnv.fromFastSnapshot(rootSnap, {
        playerCount: rootEnv.playerCount,
        encoderVersion: rootEnv.encoderVersion,
        seed: simSeed,
        skipInitialSync: true
      });
      determinizeForHouse(simEnv, rootHouseId, rng);

      let node: MctsNode = rootNode;
      let curStep: MicroStepResult = simEnv.getCurrentStepResult();
      const path: PathStep[] = [];
      let depth = 0;

      while (true) {
        // At depth > 0, check IS-MCTS compatibility with this determinized trajectory
        let actionIdx: number;
        if (depth === 0) {
          actionIdx = selectActionIdx(node, config.cPuct, config.fpuReduction);
        } else {
          if (curStep.currentPlayer !== node.actingPlayer) {
            // Chance-diverged trajectory: evaluate current state without corrupting node
            pendingLeaves.push({
              evalInput: {
                regionObs: curStep.regionObs,
                globalObs: curStep.globalObs,
                actionMask: curStep.actionMask
              },
              path,
              nodeToExpand: null,
              depth
            });
            totalDepthSum += depth;
            break;
          }
          actionIdx = selectActionIdx(
            node,
            config.cPuct,
            config.fpuReduction,
            curStep.actionMask
          );
          if (actionIdx === -1) {
            // No overlapping legal actions under this determinization
            pendingLeaves.push({
              evalInput: {
                regionObs: curStep.regionObs,
                globalObs: curStep.globalObs,
                actionMask: curStep.actionMask
              },
              path,
              nodeToExpand: null,
              depth
            });
            totalDepthSum += depth;
            break;
          }
        }

        // Apply virtual loss on traversed edge
        node.virtualLoss[actionIdx] += 1;
        path.push({ node, actionIdx });

        const actionId = node.legalActions[actionIdx];
        curStep = simEnv.step(actionId);
        depth += 1;

        if (curStep.done) {
          if (!node.children.has(actionIdx)) {
            node.children.set(
              actionIdx,
              createTerminalNode(curStep.terminalRewards, playerCount)
            );
          }
          backupAndClearVirtualLoss(path, curStep.terminalRewards, playerCount);
          totalDepthSum += depth;
          break;
        }

        if (depth >= maxDepth) {
          pendingLeaves.push({
            evalInput: {
              regionObs: curStep.regionObs,
              globalObs: curStep.globalObs,
              actionMask: curStep.actionMask
            },
            path,
            nodeToExpand: null,
            depth
          });
          totalDepthSum += depth;
          break;
        }

        const existingChild = node.children.get(actionIdx);
        if (!existingChild) {
          const childLegal = extractLegalActions(curStep.actionMask);
          const newChild = createUnexpandedNode(
            curStep.currentPlayer,
            childLegal,
            playerCount
          );
          node.children.set(actionIdx, newChild);

          const evalIdx = pendingLeaves.length;
          pendingLeaves.push({
            evalInput: {
              regionObs: curStep.regionObs,
              globalObs: curStep.globalObs,
              actionMask: curStep.actionMask
            },
            path,
            nodeToExpand: newChild,
            depth
          });
          pendingNodeToEvalIdx.set(newChild, evalIdx);
          totalDepthSum += depth;
          break;
        }

        if (existingChild.isTerminal) {
          // curStep.done was false due to chance divergence; evaluate as leaf
          pendingLeaves.push({
            evalInput: {
              regionObs: curStep.regionObs,
              globalObs: curStep.globalObs,
              actionMask: curStep.actionMask
            },
            path,
            nodeToExpand: null,
            depth
          });
          totalDepthSum += depth;
          break;
        }

        if (!existingChild.expanded) {
          // Node is already pending evaluation in this same batch
          const existingEvalIdx = pendingNodeToEvalIdx.get(existingChild);
          if (existingEvalIdx !== undefined) {
            deferredBackups.push({ path, evalIdx: existingEvalIdx });
          } else {
            pendingLeaves.push({
              evalInput: {
                regionObs: curStep.regionObs,
                globalObs: curStep.globalObs,
                actionMask: curStep.actionMask
              },
              path,
              nodeToExpand: existingChild,
              depth
            });
          }
          totalDepthSum += depth;
          break;
        }

        node = existingChild;
      }

      simsDone += 1;
    }

    if (pendingLeaves.length > 0) {
      const evalOutputs = await evalBatchFn(pendingLeaves.map((pl) => pl.evalInput));
      if (evalOutputs.length !== pendingLeaves.length) {
        throw new Error(
          `evalBatchFn returned ${evalOutputs.length} outputs for ${pendingLeaves.length} leaves`
        );
      }

      for (let i = 0; i < pendingLeaves.length; i++) {
        const pl = pendingLeaves[i];
        const out = evalOutputs[i];

        if (pl.nodeToExpand !== null && !pl.nodeToExpand.expanded) {
          pl.nodeToExpand.priors = maskAndNormalizePriors(
            out.priors,
            pl.nodeToExpand.legalActions
          );
          pl.nodeToExpand.parentValue.set(out.values);
          pl.nodeToExpand.expanded = true;
        }

        backupAndClearVirtualLoss(pl.path, out.values, playerCount);
      }

      for (let i = 0; i < deferredBackups.length; i++) {
        const db = deferredBackups[i];
        backupAndClearVirtualLoss(db.path, evalOutputs[db.evalIdx].values, playerCount);
      }
    }
  }

  // Compute normalized MCTS visit distribution piMcts (always N / sum(N))
  const piMcts = new Float32Array(actionDim);
  const L = rootNode.legalActions.length;
  let sumN = 0;
  for (let i = 0; i < L; i++) {
    sumN += rootNode.N[i];
  }

  if (sumN > 0) {
    const invSum = 1.0 / sumN;
    for (let i = 0; i < L; i++) {
      piMcts[rootNode.legalActions[i]] = rootNode.N[i] * invSum;
    }
  } else {
    for (let i = 0; i < L; i++) {
      piMcts[rootNode.legalActions[i]] = rootNode.priors[i];
    }
  }

  // Select bestAction according to temperature
  let bestActionIdx = 0;
  if (sumN === 0) {
    let bestPrior = -Infinity;
    for (let i = 0; i < L; i++) {
      if (rootNode.priors[i] > bestPrior) {
        bestPrior = rootNode.priors[i];
        bestActionIdx = i;
      }
    }
  } else if (config.temperature <= 0) {
    let bestVisits = -1;
    let bestPrior = -Infinity;
    for (let i = 0; i < L; i++) {
      const n = rootNode.N[i];
      const pr = rootNode.priors[i];
      if (n > bestVisits || (n === bestVisits && pr > bestPrior)) {
        bestVisits = n;
        bestPrior = pr;
        bestActionIdx = i;
      }
    }
  } else {
    let maxN = 0;
    for (let i = 0; i < L; i++) {
      if (rootNode.N[i] > maxN) maxN = rootNode.N[i];
    }
    const weights = new Float64Array(L);
    let weightSum = 0;
    const invTemp = 1.0 / config.temperature;
    for (let i = 0; i < L; i++) {
      const n = rootNode.N[i];
      if (n > 0) {
        const w = Math.pow(n / maxN, invTemp);
        weights[i] = w;
        weightSum += w;
      }
    }
    if (weightSum > 0 && Number.isFinite(weightSum)) {
      let r = rng() * weightSum;
      bestActionIdx = L - 1;
      for (let i = 0; i < L; i++) {
        r -= weights[i];
        if (r <= 0) {
          bestActionIdx = i;
          break;
        }
      }
    }
  }

  const rootQ = new Array<number>(playerCount).fill(0);
  if (sumN > 0) {
    for (let k = 0; k < playerCount; k++) {
      let sumW = 0;
      for (let i = 0; i < L; i++) {
        sumW += rootNode.W[i * playerCount + k];
      }
      rootQ[k] = sumW / sumN;
    }
  } else {
    for (let k = 0; k < playerCount; k++) {
      rootQ[k] = rootNode.parentValue[k];
    }
  }

  return {
    bestAction: rootNode.legalActions[bestActionIdx],
    piMcts,
    rootQ,
    totalSims: simsDone,
    avgDepth: simsDone > 0 ? totalDepthSum / simsDone : 0,
    elapsedMs: performance.now() - t0
  };
}

interface LookaheadBranch {
  candIdx: number;
  rolloutIdx: number;
  env: AgotMicroStepEnv;
  lastResult: MicroStepResult;
  done: boolean;
  stepsAdvanced: number;
  finalValues: Float32Array | null;
  sampleRng: () => number;
}

function sampleFromDistribution(
  probs: Float32Array,
  temperature: number,
  rng: () => number
): number {
  const L = probs.length;
  if (temperature <= 0) {
    let bestIdx = 0;
    let bestP = -Infinity;
    for (let i = 0; i < L; i++) {
      if (probs[i] > bestP) {
        bestP = probs[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  let maxP = 0;
  for (let i = 0; i < L; i++) {
    if (probs[i] > maxP) maxP = probs[i];
  }
  if (maxP <= 0) {
    return Math.floor(rng() * L);
  }

  const weights = new Float64Array(L);
  let weightSum = 0;
  const invTemp = 1.0 / temperature;
  for (let i = 0; i < L; i++) {
    const p = probs[i];
    if (p > 0) {
      const w = Math.pow(p / maxP, invTemp);
      weights[i] = w;
      weightSum += w;
    }
  }

  if (weightSum > 0 && Number.isFinite(weightSum)) {
    let r = rng() * weightSum;
    for (let i = 0; i < L; i++) {
      r -= weights[i];
      if (r <= 0) return i;
    }
  }
  return L - 1;
}

/**
 * Cicero-style piKL-Hedge equilibrium solver for a 2-player simultaneous subgame
 * (used for AGoT ChooseHouseCardGameState up to 7x7).
 *
 * Finds the regularized equilibrium (piMe*, piOpp*) maximizing:
 *   E[U_me(piMe, piOpp)]  - lambda * KL(piMe  || tauMe)
 *   E[U_opp(piMe, piOpp)] - lambda * KL(piOpp || tauOpp)
 * using alternating Hedge updates with linear iterate averaging.
 */
export function solvePiklBimatrixEquilibrium(
  uMe: Float64Array[],
  uOpp: Float64Array[],
  tauMe: Float64Array,
  tauOpp: Float64Array,
  piklTemp: number,
  iterations = 60
): { piMe: Float32Array; piOpp: Float32Array } {
  const nMe = tauMe.length;
  const nOpp = tauOpp.length;
  const lambda = Math.max(piklTemp, 1e-3);
  const eta = 1.5;

  const logTauMe = new Float64Array(nMe);
  for (let i = 0; i < nMe; i++) {
    logTauMe[i] = Math.log(Math.max(tauMe[i], 1e-6));
  }
  const logTauOpp = new Float64Array(nOpp);
  for (let j = 0; j < nOpp; j++) {
    logTauOpp[j] = Math.log(Math.max(tauOpp[j], 1e-6));
  }

  const piMe = new Float64Array(nMe);
  const piOpp = new Float64Array(nOpp);
  for (let i = 0; i < nMe; i++) piMe[i] = tauMe[i];
  for (let j = 0; j < nOpp; j++) piOpp[j] = tauOpp[j];

  const cumUme = new Float64Array(nMe);
  const cumUopp = new Float64Array(nOpp);
  const avgMe = new Float64Array(nMe);
  const avgOpp = new Float64Array(nOpp);
  let weightSum = 0;

  const updateSoftmax = (
    cumU: Float64Array,
    logTau: Float64Array,
    t: number,
    out: Float64Array
  ): void => {
    const n = out.length;
    const denom = t * lambda + 1.0 / eta;
    let maxScore = -Infinity;
    const scores = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const s = (cumU[i] + t * lambda * logTau[i]) / denom;
      scores[i] = s;
      if (s > maxScore) maxScore = s;
    }
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const w = Math.exp(scores[i] - maxScore);
      out[i] = w;
      sum += w;
    }
    if (sum > 0 && Number.isFinite(sum)) {
      const inv = 1.0 / sum;
      for (let i = 0; i < n; i++) out[i] *= inv;
    } else {
      const u = 1.0 / n;
      for (let i = 0; i < n; i++) out[i] = u;
    }
  };

  for (let t = 1; t <= iterations; t++) {
    // Alternating update: first compute my expected utility against current piOpp and update piMe
    for (let i = 0; i < nMe; i++) {
      let ev = 0;
      const row = uMe[i];
      for (let j = 0; j < nOpp; j++) {
        ev += row[j] * piOpp[j];
      }
      cumUme[i] += ev;
    }
    updateSoftmax(cumUme, logTauMe, t, piMe);

    // Then compute opponent's expected utility against updated piMe and update piOpp
    for (let j = 0; j < nOpp; j++) {
      let ev = 0;
      for (let i = 0; i < nMe; i++) {
        ev += piMe[i] * uOpp[i][j];
      }
      cumUopp[j] += ev;
    }
    updateSoftmax(cumUopp, logTauOpp, t, piOpp);

    // Linear iterate averaging (weight = t) for fast O(1/T) equilibrium convergence
    weightSum += t;
    for (let i = 0; i < nMe; i++) avgMe[i] += t * piMe[i];
    for (let j = 0; j < nOpp; j++) avgOpp[j] += t * piOpp[j];
  }

  const outMe = new Float32Array(nMe);
  const outOpp = new Float32Array(nOpp);
  const invW = weightSum > 0 ? 1.0 / weightSum : 1.0;
  for (let i = 0; i < nMe; i++) outMe[i] = avgMe[i] * invW;
  for (let j = 0; j < nOpp; j++) outOpp[j] = avgOpp[j] * invW;
  return { piMe: outMe, piOpp: outOpp };
}

/**
 * Exact K_me x K_opp (up to 7x7) simultaneous combat House Card subgame solver.
 * Evaluates all pairs of legal house cards under paired CRN rollouts and solves
 * the 2-player non-zero-sum (3P-aware) piKL equilibrium via alternating Hedge.
 * Returns null to fall back to standard Lookahead if opponent has <2 choices.
 */
async function tryRunCombatEquilibriumSearch(
  rootEnv: AgotMicroStepEnv,
  rootStep: MicroStepResult,
  rootLegalActions: number[],
  rootPriors: Float32Array,
  config: LookaheadConfig,
  evalBatchFn: EvalBatchFn,
  rng: () => number,
  t0: number
): Promise<MctsResult | null> {
  const playerCount = rootEnv.playerCount;
  const actionDim = rootEnv.actionDim;
  const rootSnap: EnvFastSnapshot = rootEnv.exportFastSnapshot();
  const rootHouseId = rootEnv.getMetadata().houseIds[rootStep.currentPlayer];
  const myPlayer = rootStep.currentPlayer;

  const envSeed = Math.floor(rng() * 0xffffffff) >>> 0;
  const detSeed = Math.floor(rng() * 0xffffffff) >>> 0;
  const sampleSeed = Math.floor(rng() * 0xffffffff) >>> 0;

  // Probe opponent's player index and legal house cards
  const probeEnv = AgotMicroStepEnv.fromFastSnapshot(rootSnap, {
    playerCount,
    encoderVersion: rootEnv.encoderVersion,
    seed: envSeed,
    skipInitialSync: true
  });
  determinizeForHouse(probeEnv, rootHouseId, createPrng(detSeed));
  const probeRes = probeEnv.step(rootLegalActions[0]);
  if (
    probeRes.done ||
    !(probeEnv.getEntireGame().leafState instanceof ChooseHouseCardGameState) ||
    probeRes.currentPlayer === myPlayer
  ) {
    return null;
  }
  const oppPlayer = probeRes.currentPlayer;
  const oppLegalActions = extractLegalActions(probeRes.actionMask);
  if (oppLegalActions.length < 2) {
    return null;
  }

  // Obtain leak-free simultaneous opponent prior policy tau_opp before rootHouse plays a card
  const oppObsEnv = AgotMicroStepEnv.fromFastSnapshot(rootSnap, {
    playerCount,
    encoderVersion: rootEnv.encoderVersion,
    seed: envSeed,
    skipInitialSync: true
  });
  determinizeForHouse(oppObsEnv, rootHouseId, createPrng(detSeed));
  oppObsEnv.resyncCurrentStepResult(oppPlayer);
  const oppPreStep = oppObsEnv.getCurrentStepResult();
  if (oppPreStep.done || oppPreStep.currentPlayer !== oppPlayer) {
    return null;
  }
  const oppEvals = await evalBatchFn([
    {
      regionObs: oppPreStep.regionObs,
      globalObs: oppPreStep.globalObs,
      actionMask: oppPreStep.actionMask
    }
  ]);
  if (oppEvals.length !== 1) {
    return null;
  }
  const oppPriorsAll = maskAndNormalizePriors(oppEvals[0].priors, oppLegalActions);

  // Use all legal house cards (at most 7 in AGoT 2E) sorted by prior
  const maxCards = Math.max(7, Math.floor(config.topK));
  const myOrder = Array.from({ length: rootLegalActions.length }, (_, i) => i).sort(
    (a, b) => rootPriors[b] - rootPriors[a] || rootLegalActions[a] - rootLegalActions[b]
  );
  const oppOrder = Array.from({ length: oppLegalActions.length }, (_, i) => i).sort(
    (a, b) => oppPriorsAll[b] - oppPriorsAll[a] || oppLegalActions[a] - oppLegalActions[b]
  );
  const kMe = Math.min(rootLegalActions.length, maxCards);
  const kOpp = Math.min(oppLegalActions.length, maxCards);

  const myCards = new Array<number>(kMe);
  const tauMe = new Float64Array(kMe);
  let tauMeSum = 0;
  for (let i = 0; i < kMe; i++) {
    const idx = myOrder[i];
    myCards[i] = rootLegalActions[idx];
    tauMe[i] = rootPriors[idx];
    tauMeSum += tauMe[i];
  }
  if (tauMeSum > 0) {
    for (let i = 0; i < kMe; i++) tauMe[i] /= tauMeSum;
  } else {
    for (let i = 0; i < kMe; i++) tauMe[i] = 1.0 / kMe;
  }

  const oppCards = new Array<number>(kOpp);
  const tauOpp = new Float64Array(kOpp);
  let tauOppSum = 0;
  for (let j = 0; j < kOpp; j++) {
    const idx = oppOrder[j];
    oppCards[j] = oppLegalActions[idx];
    tauOpp[j] = oppPriorsAll[idx];
    tauOppSum += tauOpp[j];
  }
  if (tauOppSum > 0) {
    for (let j = 0; j < kOpp; j++) tauOpp[j] /= tauOppSum;
  } else {
    for (let j = 0; j < kOpp; j++) tauOpp[j] = 1.0 / kOpp;
  }

  // Spawn all kMe * kOpp branches with paired CRN seeds so every card matchup faces identical decks
  const branches: LookaheadBranch[] = [];
  for (let i = 0; i < kMe; i++) {
    for (let j = 0; j < kOpp; j++) {
      const simEnv = AgotMicroStepEnv.fromFastSnapshot(rootSnap, {
        playerCount,
        encoderVersion: rootEnv.encoderVersion,
        seed: envSeed,
        skipInitialSync: true
      });
      determinizeForHouse(simEnv, rootHouseId, createPrng(detSeed));
      let res = simEnv.step(myCards[i]);
      let stepsAdv = 1;
      if (!res.done && res.currentPlayer === oppPlayer && res.actionMask[oppCards[j]] === 1) {
        res = simEnv.step(oppCards[j]);
        stepsAdv += 1;
      }
      branches.push({
        candIdx: i,
        rolloutIdx: j,
        env: simEnv,
        lastResult: res,
        done: res.done,
        stepsAdvanced: stepsAdv,
        finalValues: res.done ? Float32Array.from(res.terminalRewards) : null,
        sampleRng: createPrng(sampleSeed)
      });
    }
  }

  // Lockstep batched rollout through combat resolution (VSB, card abilities, retreats) + post-combat follow-up
  const baseHorizon = Math.max(0, Math.floor(config.horizon));
  const combatHorizon = baseHorizon > 0 ? Math.min(baseHorizon, 12) : 0;
  for (let stepIdx = 1; stepIdx <= combatHorizon; stepIdx++) {
    const activeBranches: LookaheadBranch[] = [];
    const activeReqs: LeafEvalInput[] = [];
    for (let idx = 0; idx < branches.length; idx++) {
      const b = branches[idx];
      if (!b.done) {
        activeBranches.push(b);
        activeReqs.push({
          regionObs: b.lastResult.regionObs,
          globalObs: b.lastResult.globalObs,
          actionMask: b.lastResult.actionMask
        });
      }
    }
    if (activeBranches.length === 0) break;

    const stepEvals = await evalBatchFn(activeReqs);
    if (stepEvals.length !== activeBranches.length) {
      throw new Error(
        `evalBatchFn returned ${stepEvals.length} outputs for ${activeBranches.length} combat branches`
      );
    }
    for (let idx = 0; idx < activeBranches.length; idx++) {
      const b = activeBranches[idx];
      const legal = extractLegalActions(b.lastResult.actionMask);
      const maskedPriors = maskAndNormalizePriors(stepEvals[idx].priors, legal);
      const chosenLegalIdx = sampleFromDistribution(maskedPriors, 0.0, b.sampleRng);
      b.lastResult = b.env.step(legal[chosenLegalIdx]);
      b.stepsAdvanced += 1;
      if (b.lastResult.done) {
        b.done = true;
        b.finalValues = Float32Array.from(b.lastResult.terminalRewards);
      }
    }
  }

  // Batch-evaluate terminal leaves
  const stillActive: LookaheadBranch[] = [];
  const leafReqs: LeafEvalInput[] = [];
  for (let idx = 0; idx < branches.length; idx++) {
    const b = branches[idx];
    if (!b.done) {
      stillActive.push(b);
      leafReqs.push({
        regionObs: b.lastResult.regionObs,
        globalObs: b.lastResult.globalObs,
        actionMask: b.lastResult.actionMask
      });
    }
  }
  if (leafReqs.length > 0) {
    const finalEvals = await evalBatchFn(leafReqs);
    if (finalEvals.length !== stillActive.length) {
      throw new Error(
        `evalBatchFn returned ${finalEvals.length} outputs for ${stillActive.length} combat leaves`
      );
    }
    for (let idx = 0; idx < stillActive.length; idx++) {
      stillActive[idx].finalValues = Float32Array.from(finalEvals[idx].values);
    }
  }

  // Build payoff matrices U_me[i][j], U_opp[i][j] and solve piKL equilibrium
  const uMe: Float64Array[] = Array.from({ length: kMe }, () => new Float64Array(kOpp));
  const uOpp: Float64Array[] = Array.from({ length: kMe }, () => new Float64Array(kOpp));
  let totalStepsAdvanced = 0;
  for (let i = 0; i < kMe; i++) {
    for (let j = 0; j < kOpp; j++) {
      const b = branches[i * kOpp + j];
      totalStepsAdvanced += b.stepsAdvanced;
      const vals = b.finalValues!;
      uMe[i][j] = vals[myPlayer];
      uOpp[i][j] = vals[oppPlayer];
    }
  }

  const { piMe, piOpp } = solvePiklBimatrixEquilibrium(
    uMe,
    uOpp,
    tauMe,
    tauOpp,
    config.piklTemp,
    60
  );

  const piMcts = new Float32Array(actionDim);
  for (let i = 0; i < kMe; i++) {
    piMcts[myCards[i]] = piMe[i];
  }

  const bestCardIdx = sampleFromDistribution(piMe, config.temperature, rng);
  const rootQ = new Array<number>(playerCount).fill(0);
  for (let i = 0; i < kMe; i++) {
    for (let j = 0; j < kOpp; j++) {
      const w = piMe[i] * piOpp[j];
      const vals = branches[i * kOpp + j].finalValues!;
      for (let p = 0; p < playerCount; p++) {
        rootQ[p] += w * vals[p];
      }
    }
  }

  const totalSims = kMe * kOpp;
  return {
    bestAction: myCards[bestCardIdx],
    piMcts,
    rootQ,
    totalSims,
    avgDepth: totalSims > 0 ? totalStepsAdvanced / totalSims : 0,
    elapsedMs: performance.now() - t0
  };
}

/**
 * Cicero-style Macro-Rollout Lookahead + piKL Search.
 * Expands top-K root actions by prior, determinizes each rollout for Fog-of-War,
 * steps all K*M branches in lockstep batches up to `horizon` micro-steps,
 * evaluates leaves with the multi-player Critic, and computes piKL over candidates.
 */
export async function runLookaheadSearch(
  rootEnv: AgotMicroStepEnv,
  config: LookaheadConfig,
  evalBatchFn: EvalBatchFn
): Promise<MctsResult> {
  const t0 = performance.now();
  const rootStep = rootEnv.getCurrentStepResult();
  if (rootStep.done) {
    throw new Error("runLookaheadSearch called on terminal MicroStepResult");
  }

  const playerCount = rootEnv.playerCount;
  const actionDim = rootEnv.actionDim;
  const rootLegalActions = extractLegalActions(rootStep.actionMask);

  // Short-circuit immediately when only one legal action exists
  if (rootLegalActions.length <= 1) {
    if (rootLegalActions.length === 0) {
      throw new Error("runLookaheadSearch called with zero legal actions");
    }
    const soleAction = rootLegalActions[0];
    const piMcts = new Float32Array(actionDim);
    piMcts[soleAction] = 1.0;
    return {
      bestAction: soleAction,
      piMcts,
      rootQ: new Array<number>(playerCount).fill(0),
      totalSims: 0,
      avgDepth: 0,
      elapsedMs: performance.now() - t0
    };
  }

  const baseSeed =
    config.seed !== undefined
      ? config.seed >>> 0
      : ((rootStep.episodeSteps + 1) * 2654435761) >>> 0;
  const rng = createPrng(baseSeed);

  // Step 1: Evaluate root once to obtain priors over legal actions
  const rootEvals = await evalBatchFn([
    {
      regionObs: rootStep.regionObs,
      globalObs: rootStep.globalObs,
      actionMask: rootStep.actionMask
    }
  ]);
  if (rootEvals.length !== 1) {
    throw new Error(`Expected 1 root evaluation output, got ${rootEvals.length}`);
  }
  const rootPriors = maskAndNormalizePriors(rootEvals[0].priors, rootLegalActions);

  // Step 1b: On ChooseHouseCardGameState, solve the exact K_me x K_opp (<=7x7) combat
  // simultaneous-move subgame via Cicero piKL-Hedge equilibrium when enabled.
  const rootLeaf = rootEnv.getEntireGame().leafState;
  if (config.useCombatSolver !== false && rootLeaf instanceof ChooseHouseCardGameState) {
    const combatRes = await tryRunCombatEquilibriumSearch(
      rootEnv,
      rootStep,
      rootLegalActions,
      rootPriors,
      config,
      evalBatchFn,
      rng,
      t0
    );
    if (combatRes !== null) {
      return combatRes;
    }
  }

  // Step 2: Select top-K candidate root actions sorted by descending root prior.
  // During PlaceOrdersGameState, exact-duplicate non-star order tokens (def+1: 3/4, sup: 6/7,
  // cp: 9/10, raid: 12/13) are deduplicated (merging twin prior mass) and we ensure 5-family
  // coverage (March/Defense/Support/CP/Raid) plus the top runner-up variant so Lookahead
  // never gets blind-spotted by duplicate tokens.
  const isPlaceOrders = rootLeaf instanceof PlaceOrdersGameState;
  const L = rootLegalActions.length;
  const sortedIndices = Array.from({ length: L }, (_, i) => i);
  sortedIndices.sort((a, b) => {
    const diff = rootPriors[b] - rootPriors[a];
    if (diff !== 0) return diff;
    return rootLegalActions[a] - rootLegalActions[b];
  });

  const baseTopK = Math.max(1, Math.floor(config.topK));
  let candidates: number[];
  let candPriors: Float64Array;

  if (isPlaceOrders && L > 1) {
    // Collapse mechanically identical order token pairs into their higher-prior representative
    const canonicalOrderKey = (act: number): number => {
      if (act === 4) return 3; // defensePlusOne twin
      if (act === 7) return 6; // support twin
      if (act === 10) return 9; // consolidatePower twin
      if (act === 13) return 12; // raid twin
      return act;
    };

    const dedupMap = new Map<number, { act: number; prior: number }>();
    for (const idx of sortedIndices) {
      const act = rootLegalActions[idx];
      const prior = rootPriors[idx];
      const key = canonicalOrderKey(act);
      const existing = dedupMap.get(key);
      if (!existing) {
        dedupMap.set(key, { act, prior });
      } else {
        existing.prior += prior;
      }
    }

    const dedupList = Array.from(dedupMap.values()).sort((a, b) => {
      const diff = b.prior - a.prior;
      if (diff !== 0) return diff;
      return a.act - b.act;
    });

    const targetK = Math.min(dedupList.length, baseTopK);

    const chosen: Array<{ act: number; prior: number }> = [];
    const chosenActs = new Set<number>();

    if (targetK >= 5) {
      // Ensure top-1 representative from each available order family (0:March, 1:Def, 2:Sup, 3:CP, 4:Raid)
      const seenFamilies = new Set<number>();
      for (const item of dedupList) {
        if (item.act >= 0 && item.act < 15) {
          const fam = Math.floor(item.act / 3);
          if (!seenFamilies.has(fam)) {
            seenFamilies.add(fam);
            chosen.push(item);
            chosenActs.add(item.act);
            if (chosen.length >= targetK) break;
          }
        }
      }
    }

    // Fill remaining slots by descending merged prior (e.g., March+1* vs March+0, CP* vs CP)
    for (const item of dedupList) {
      if (chosen.length >= targetK) break;
      if (!chosenActs.has(item.act)) {
        chosen.push(item);
        chosenActs.add(item.act);
      }
    }

    chosen.sort((a, b) => {
      const diff = b.prior - a.prior;
      if (diff !== 0) return diff;
      return a.act - b.act;
    });

    candidates = chosen.map((c) => c.act);
    candPriors = Float64Array.from(chosen.map((c) => c.prior));
  } else {
    const K0 = Math.min(baseTopK, L);
    candidates = new Array<number>(K0);
    candPriors = new Float64Array(K0);
    for (let k = 0; k < K0; k++) {
      const idx = sortedIndices[k];
      candidates[k] = rootLegalActions[idx];
      candPriors[k] = rootPriors[idx];
    }
  }
  const K = candidates.length;

  // Step 3: Clone & determinize K * M branches and immediately apply each candidate action
  const rootSnap: EnvFastSnapshot = rootEnv.exportFastSnapshot();
  const rootHouseId = rootEnv.getMetadata().houseIds[rootStep.currentPlayer];
  const isSimultaneousHidden =
    isPlaceOrders ||
    rootLeaf instanceof BiddingGameState ||
    rootLeaf instanceof ChooseHouseCardGameState;

  const M = Math.max(
    1,
    Math.floor(
      isSimultaneousHidden
        ? Math.max(config.rolloutsPerAction, config.simRolloutsOnHidden)
        : config.rolloutsPerAction
    )
  );

  const useCrn = config.useCrn !== false;
  const rolloutEnvSeeds = new Uint32Array(M);
  const rolloutDetSeeds = new Uint32Array(M);
  const rolloutSampleSeeds = new Uint32Array(M);
  if (useCrn) {
    for (let m = 0; m < M; m++) {
      rolloutEnvSeeds[m] = Math.floor(rng() * 0xffffffff) >>> 0;
      rolloutDetSeeds[m] = Math.floor(rng() * 0xffffffff) >>> 0;
      rolloutSampleSeeds[m] = Math.floor(rng() * 0xffffffff) >>> 0;
    }
  }

  const branches: LookaheadBranch[] = [];
  for (let k = 0; k < K; k++) {
    for (let m = 0; m < M; m++) {
      const simSeed = useCrn ? rolloutEnvSeeds[m] : Math.floor(rng() * 0xffffffff) >>> 0;
      const detRng = useCrn ? createPrng(rolloutDetSeeds[m]) : rng;
      const sampleRng = useCrn ? createPrng(rolloutSampleSeeds[m]) : rng;
      const simEnv = AgotMicroStepEnv.fromFastSnapshot(rootSnap, {
        playerCount: rootEnv.playerCount,
        encoderVersion: rootEnv.encoderVersion,
        seed: simSeed,
        skipInitialSync: true
      });
      determinizeForHouse(simEnv, rootHouseId, detRng);
      const firstRes = simEnv.step(candidates[k]);
      branches.push({
        candIdx: k,
        rolloutIdx: m,
        env: simEnv,
        lastResult: firstRes,
        done: firstRes.done,
        stepsAdvanced: 1,
        finalValues: firstRes.done ? Float32Array.from(firstRes.terminalRewards) : null,
        sampleRng
      });
    }
  }

  // Step 4: Lockstep batched rollout for stepIdx = 1 .. effectiveHorizon
  // During Planning Phase (PlaceOrdersGameState), all houses placing orders consumes ~15-27
  // micro-steps before Action Phase resolves Raids, Marches, Combats, and Consolidate Power.
  // Scale horizon by 2.0x on PlaceOrders so Lookahead observes Action Phase consequences.
  const baseHorizon = Math.max(0, Math.floor(config.horizon));
  const horizon =
    isPlaceOrders && baseHorizon > 0
      ? Math.max(baseHorizon, Math.round(baseHorizon * 2.0))
      : baseHorizon;
  for (let stepIdx = 1; stepIdx <= horizon; stepIdx++) {
    const activeBranches: LookaheadBranch[] = [];
    const activeReqs: LeafEvalInput[] = [];
    for (let i = 0; i < branches.length; i++) {
      const b = branches[i];
      if (!b.done) {
        activeBranches.push(b);
        activeReqs.push({
          regionObs: b.lastResult.regionObs,
          globalObs: b.lastResult.globalObs,
          actionMask: b.lastResult.actionMask
        });
      }
    }
    if (activeBranches.length === 0) {
      break;
    }

    const stepEvals = await evalBatchFn(activeReqs);
    if (stepEvals.length !== activeBranches.length) {
      throw new Error(
        `evalBatchFn returned ${stepEvals.length} outputs for ${activeBranches.length} rollout branches`
      );
    }

    for (let i = 0; i < activeBranches.length; i++) {
      const b = activeBranches[i];
      const legal = extractLegalActions(b.lastResult.actionMask);
      const maskedPriors = maskAndNormalizePriors(stepEvals[i].priors, legal);
      const useGreedy = b.rolloutIdx === 0 || config.rolloutSampleTemp <= 0;
      const chosenLegalIdx = sampleFromDistribution(
        maskedPriors,
        useGreedy ? 0.0 : config.rolloutSampleTemp,
        b.sampleRng
      );
      const act = legal[chosenLegalIdx];

      b.lastResult = b.env.step(act);
      b.stepsAdvanced += 1;
      if (b.lastResult.done) {
        b.done = true;
        b.finalValues = Float32Array.from(b.lastResult.terminalRewards);
      }
    }
  }

  // Step 5: Batch-evaluate all still-active leaves to get terminal Critic values
  const stillActive: LookaheadBranch[] = [];
  const leafReqs: LeafEvalInput[] = [];
  for (let i = 0; i < branches.length; i++) {
    const b = branches[i];
    if (!b.done) {
      stillActive.push(b);
      leafReqs.push({
        regionObs: b.lastResult.regionObs,
        globalObs: b.lastResult.globalObs,
        actionMask: b.lastResult.actionMask
      });
    }
  }

  if (leafReqs.length > 0) {
    const finalEvals = await evalBatchFn(leafReqs);
    if (finalEvals.length !== stillActive.length) {
      throw new Error(
        `evalBatchFn returned ${finalEvals.length} outputs for ${stillActive.length} final leaves`
      );
    }
    for (let i = 0; i < stillActive.length; i++) {
      stillActive[i].finalValues = Float32Array.from(finalEvals[i].values);
    }
  }

  // Step 6: Average value vectors across rollouts m = 0..M-1 for each candidate k
  const Q: Float64Array[] = Array.from({ length: K }, () => new Float64Array(playerCount));
  let totalStepsAdvanced = 0;
  for (let k = 0; k < K; k++) {
    for (let m = 0; m < M; m++) {
      const b = branches[k * M + m];
      totalStepsAdvanced += b.stepsAdvanced;
      const vals = b.finalValues!;
      for (let j = 0; j < playerCount; j++) {
        Q[k][j] += vals[j];
      }
    }
    for (let j = 0; j < playerCount; j++) {
      Q[k][j] /= M;
    }
  }

  // Step 7: Compute Cicero piKL distribution over candidates for root acting player p
  const p = rootStep.currentPlayer;
  let maxQp = -Infinity;
  for (let k = 0; k < K; k++) {
    if (Q[k][p] > maxQp) maxQp = Q[k][p];
  }

  const piK = new Float32Array(K);
  if (config.piklTemp <= 0) {
    let bestK = 0;
    let bestVal = -Infinity;
    let bestPrior = -Infinity;
    for (let k = 0; k < K; k++) {
      if (Q[k][p] > bestVal || (Q[k][p] === bestVal && candPriors[k] > bestPrior)) {
        bestVal = Q[k][p];
        bestPrior = candPriors[k];
        bestK = k;
      }
    }
    piK[bestK] = 1.0;
  } else {
    const logScores = new Float64Array(K);
    let maxLogScore = -Infinity;
    const invPiklTemp = 1.0 / config.piklTemp;
    for (let k = 0; k < K; k++) {
      const ls =
        Math.log(Math.max(candPriors[k], 1e-6)) + (Q[k][p] - maxQp) * invPiklTemp;
      logScores[k] = ls;
      if (ls > maxLogScore) maxLogScore = ls;
    }

    let expSum = 0;
    for (let k = 0; k < K; k++) {
      const w = Math.exp(logScores[k] - maxLogScore);
      piK[k] = w;
      expSum += w;
    }
    if (expSum > 0 && Number.isFinite(expSum)) {
      const invSum = 1.0 / expSum;
      for (let k = 0; k < K; k++) {
        piK[k] *= invSum;
      }
    } else {
      const u = 1.0 / K;
      for (let k = 0; k < K; k++) {
        piK[k] = u;
      }
    }
  }

  const piMcts = new Float32Array(actionDim);
  for (let k = 0; k < K; k++) {
    piMcts[candidates[k]] = piK[k];
  }

  const bestCandIdx = sampleFromDistribution(piK, config.temperature, rng);
  const rootQ = new Array<number>(playerCount).fill(0);
  for (let k = 0; k < K; k++) {
    const w = piK[k];
    for (let j = 0; j < playerCount; j++) {
      rootQ[j] += w * Q[k][j];
    }
  }

  const totalSims = K * M;
  return {
    bestAction: candidates[bestCandIdx],
    piMcts,
    rootQ,
    totalSims,
    avgDepth: totalSims > 0 ? totalStepsAdvanced / totalSims : 0,
    elapsedMs: performance.now() - t0
  };
}
