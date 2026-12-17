// Always import headlessEnv first to initialize window timers and EntireGame import order
import "./headlessEnv";

import * as http from "http";
import * as fs from "fs";
import * as path from "path";
import { spawn } from "child_process";
import EntireGame from "../src/common/EntireGame";
import IngameGameState from "../src/common/ingame-game-state/IngameGameState";
import GameEndedGameState from "../src/common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import CancelledGameState from "../src/common/cancelled-game-state/CancelledGameState";
import { GameLogData } from "../src/common/ingame-game-state/game-data-structure/GameLog";
import { BLOCKED } from "../src/common/ingame-game-state/game-data-structure/Region";
import HouseCard, { HouseCardState } from "../src/common/ingame-game-state/game-data-structure/house-card/HouseCard";
import orders from "../src/common/ingame-game-state/game-data-structure/orders";
import { westerosCardTypes } from "../src/common/ingame-game-state/game-data-structure/westeros-card/westerosCardTypes";
import GameReplayManager from "../src/client/game-replay/GameReplayManager";
import EntireGameSnapshot from "../src/client/game-replay/EntireGameSnapshot";
import allKnownHouseCards from "../src/client/utils/houseCardHelper";

const HOST = process.env.REPLAY_HOST || "127.0.0.1";
const PORT = Number(process.env.REPLAY_PORT || 5080);

const AI_TRAINING_DIR = __dirname;
const SERVER_ROOT = path.resolve(AI_TRAINING_DIR, "..");
const REPLAYS_DIR = process.env.REPLAY_DIR
  ? path.resolve(process.env.REPLAY_DIR)
  : path.join(AI_TRAINING_DIR, "replays");
const ARCHIVES_DIR = path.resolve(SERVER_ROOT, "../../match-archives");
const LIVE_SAVE_PATH = path.join(SERVER_ROOT, "src/server/website-client/local-entire-game.json");
const PUBLIC_IMAGES_DIR = path.join(SERVER_ROOT, "public/images");
const UI_INDEX_PATH = path.join(AI_TRAINING_DIR, "replay-ui/index.html");
const PYTHON_EXE =
  process.env.AGOT_PYTHON_EXE ||
  (process.platform === "win32" ? "D:\\miniconda3\\envs\\agot-rl\\python.exe" : "python");
const RECORD_SCRIPT_PATH = path.join(AI_TRAINING_DIR, "python/record_matches.py");

function resolveDefaultRecordCheckpoint(): string | null {
  if (process.env.REPLAY_RECORD_CKPT) {
    return process.env.REPLAY_RECORD_CKPT;
  }
  const candidates = [
    "ai-training/checkpoints/3p_4070ti_v6/champion.pt",
    "ai-training/checkpoints/3p_4070ti_v5/champion.pt",
    "ai-training/checkpoints/3p_4070ti_v5/best.pt",
    "ai-training/checkpoints/3p_4070ti_v4/best.pt",
    "ai-training/checkpoints/3p_4070ti_v3/latest.pt",
    "ai-training/checkpoints/3p_4070ti_v2/latest.pt"
  ];
  for (const rel of candidates) {
    if (fs.existsSync(path.join(SERVER_ROOT, rel))) {
      return rel;
    }
  }
  return null;
}

export type MatchSource = "rl" | "archive" | "live";

export interface StandingEntry {
  houseId: string;
  name: string;
  zhName: string;
  color: string;
  victoryPoints: number;
  landAreaCount: number;
  supply: number;
  powerTokens: number;
  ironThronePos: number;
}

export interface MatchSummary {
  id: string;
  source: MatchSource;
  category: string;
  title: string;
  playerCount: number;
  houses: string[];
  seatControllers: Record<string, string>;
  winner: string | null;
  winType: string;
  rounds: number;
  logCount: number;
  hasValueTimeline: boolean;
  hasChat: boolean;
  finalStandings: StandingEntry[];
  createdAt: string;
  relPath: string;
}

interface DiscoveredRecord {
  summary: MatchSummary;
  filePath: string;
  metaPath: string | null;
  chatPath: string | null;
  mtimeKey: string;
}

interface StaticRegionInfo {
  id: string;
  name: string;
  zhName: string;
  type: string;
  blocked: boolean;
  castleLevel: number;
  supplyIcons: number;
  crownIcons: number;
  unitSlot: { point: { x: number; y: number }; width: number };
  orderSlot: { x: number; y: number };
  powerTokenSlot: { x: number; y: number };
  garrisonSlot: { x: number; y: number };
  nameSlot: { x: number; y: number };
  polygonPoints: string;
}

interface HouseCardMetaInfo {
  id: string;
  name: string;
  combatStrength: number;
  swordIcons: number;
  towerIcons: number;
  image: string | null;
}

interface HouseMetaInfo {
  id: string;
  name: string;
  zhName: string;
  color: string;
  highlightColor: string;
  houseCards: Record<string, HouseCardMetaInfo>;
}

interface CombatSideBreakdown {
  army: number;
  armyUnits: string[];
  woundedUnits: string[];
  orderBonus: number;
  support: number;
  garrison: number;
  houseCardStrength: number;
  valyrianSteelBlade: number;
  tidesOfBattleCard: string | null;
}

interface CombatDetail {
  attacker: string;
  defender: string;
  attackingRegion: string;
  defendingRegion: string;
  winner: string;
  attackerCard: string | null;
  defenderCard: string | null;
  attackerTotal: number;
  defenderTotal: number;
  attackerBreakdown: CombatSideBreakdown;
  defenderBreakdown: CombatSideBreakdown;
}

interface FrameArrow {
  from: string;
  to: string;
  color: string;
  kind?: "march" | "raid" | "retreat";
}

interface FrameRegionState {
  id: string;
  controller: string | null;
  controlPowerToken: string | null;
  garrison: number;
  loyaltyTokens: number;
  units: { type: string; house: string; wounded: boolean }[];
  order: { type: string; restricted?: boolean } | null;
}

interface FrameHouseState {
  id: string;
  victoryPoints: number;
  landAreaCount: number;
  supply: number;
  powerTokens: number;
  isVassal: boolean;
  houseCards: { id: string; state: HouseCardState }[];
}

interface TimelineFrame {
  frameIndex: number;
  logIndex: number;
  round: number;
  eventType: string;
  summary: string;
  timestamp: string;
  combatDetail?: CombatDetail;
  highlights: {
    regions: Record<string, string>;
    arrows: FrameArrow[];
  };
  regions: FrameRegionState[];
  houses: FrameHouseState[];
  tracks: {
    ironThrone: string[];
    fiefdoms: string[];
    kingsCourt: string[];
    wildlingStrength: number;
    vsbUsed: boolean;
  };
}

interface NormalizedValuePoint {
  stepIndex: number;
  logIndex: number | null;
  round: number | null;
  houseValues: Record<string, number>;
  entropy?: number;
}

interface ChatMessageEntry {
  id: string;
  roomId: string;
  isPublic: boolean;
  roomLabel: string;
  senderUserId: string;
  senderName: string;
  senderHouseId: string | null;
  participants: string[];
  text: string;
  createdAt: string;
}

interface MatchTimelinePayload {
  match: MatchSummary;
  mapWidth: number;
  mapHeight: number;
  mapImage: string;
  regions: Record<string, StaticRegionInfo>;
  houseMeta: Record<string, HouseMetaInfo>;
  frames: TimelineFrame[];
  meta: Record<string, unknown> | null;
  valueTimeline: NormalizedValuePoint[];
  chatMessages: ChatMessageEntry[];
}

const HOUSE_ZH: Record<string, string> = {
  baratheon: "拜拉席恩",
  lannister: "兰尼斯特",
  stark: "史塔克",
  greyjoy: "葛雷乔伊",
  tyrell: "提利尔",
  martell: "马泰尔",
  arryn: "艾林",
  bolton: "波顿",
  targaryen: "坦格利安"
};

const UNIT_ZH: Record<string, string> = {
  footman: "步兵",
  knight: "骑士",
  "siege-engine": "攻城车",
  ship: "战舰",
  dragon: "巨龙"
};

const ORDER_ZH: Record<string, string> = {
  "march-minus-one": "行军-1",
  march: "行军",
  "march-plus-one": "行军+1",
  "defense-plus-one": "防御+1",
  "defense-plus-two": "防御+2",
  "defense-plus-three": "防御+3",
  support: "支援",
  "support-plus-one": "支援+1",
  "consolidate-power": "巩固权力",
  "special-consolidate-power": "巩固权力★",
  raid: "劫掠",
  "special-raid": "劫掠★",
  "raid-support-plus-one": "劫掠/支援+1",
  "defense-plus-one-muster": "防御+1/募兵",
  "sea-march": "海运-1",
  "sea-support": "海战支援",
  "sea-iron-bank": "铁金库"
};

const TRACK_ZH = ["铁王座", "封地", "御前会议"];

const REGION_ZH: Record<string, string> = {
  "castle-black": "黑城堡",
  karhold: "卡霍城",
  winterfell: "临冬城",
  "port-of-winterfell": "临冬城港",
  "the-stony-shore": "绝望海岸",
  "white-harbor": "白港",
  "port-of-white-harbor": "白港港",
  "widows-watch": "寡妇望",
  "moat-cailin": "卡林湾",
  "greywater-watch": "灰水望",
  "flints-finger": "燧石指",
  seagard: "海疆城",
  "the-twins": "孪河城",
  "the-fingers": "五指半岛",
  "the-mountains-of-the-moon": "明月山脉",
  "the-eyrie": "鹰巢城",
  "port-of-the-eyrie": "鹰巢城港",
  riverrun: "奔流城",
  lannisport: "兰尼斯港",
  "port-of-lannisport": "兰尼斯港(港)",
  "stoney-sept": "石堂镇",
  harrenhal: "赫伦堡",
  "crackclaw-point": "蟹爪半岛",
  dragonstone: "龙石岛",
  "port-of-dragonstone": "龙石岛港",
  "kings-landing": "君临",
  blackwater: "黑水河",
  "searoad-marches": "海路边疆",
  highgarden: "高庭",
  "the-reach": "河湾地",
  kingswood: "御林",
  "storms-end": "风息堡",
  "port-of-storms-end": "风息堡港",
  oldtown: "旧镇",
  "port-of-oldtown": "旧镇港",
  "dornish-marches": "多恩边疆",
  "three-towers": "三塔城",
  starfall: "星坠城",
  "princes-pass": "亲王隘口",
  "the-boneway": "骨路",
  yronwood: "伊伦伍德",
  "salt-shore": "盐海岸",
  sunspear: "阳戟城",
  "port-of-sunspear": "阳戟城港",
  "the-arbor": "青亭岛",
  pyke: "派克城",
  "port-of-pyke": "派克港",
  "bay-of-ice": "冰湾",
  "sunset-sea": "日落之海",
  "ironmans-bay": "铁民湾",
  "the-golden-sound": "金海湾",
  "west-summer-sea": "西夏日海",
  "redwyne-straights": "雷德温海峡",
  "east-summer-sea": "东夏日海",
  "sea-of-dorne": "多恩海",
  "shipbreaker-bay": "破船湾",
  "blackwater-bay": "黑水湾",
  "the-narrow-sea": "狭海",
  "the-shivering-sea": "颤抖海"
};

const WESTEROS_CARD_ZH: Record<string, string> = {
  "last-days-of-summer": "盛夏的尾声",
  "winter-is-coming": "凛冬将至",
  supply: "补给",
  "game-of-thrones": "权力的游戏",
  mustering: "集结兵力",
  "a-throne-of-blades": "刀剑王座",
  "clash-of-kings": "列王的纷争",
  "dark-wings-dark-words": "黑翼黑言",
  "feast-for-crows": "群鸦的盛宴",
  "sea-of-storms": "风暴之海",
  "web-of-lies": "谎言之网",
  "storm-of-swords": "冰雨的风暴",
  "rains-of-autumn": "秋雨绵绵",
  "put-to-the-sword": "剑下亡魂",
  "wildlings-attack": "野人入侵",
  "mustering-affc": "集结兵力",
  "rally-the-men": "重整旗鼓",
  "the-burden-of-power": "权力的重担",
  famine: "饥荒"
};

const WILDLING_CARD_ZH: Record<string, string> = {
  "silence-at-the-wall": "长城寂静",
  "preemptive-raid": "先发制人",
  "crow-killers": "乌鸦杀手",
  "rattleshirts-raiders": "叮当衫的掠夺者",
  "massing-on-the-milkwater": "奶水河集结",
  "a-king-beyond-the-wall": "塞外之王",
  "mammoth-riders": "猛犸骑兵",
  "the-horde-descends": "大军压境",
  "skinchanger-scout": "易形斥候"
};

const HOUSE_CARD_IMAGE_MAP: Record<string, string> = {
  "stannis-baratheon": "/images/house-cards/Stannis.png",
  "renly-baratheon": "/images/house-cards/Renly.png",
  "ser-davos-seaworth": "/images/house-cards/Davos.png",
  "brienne-of-tarth": "/images/house-cards/Brienne.png",
  melisandre: "/images/house-cards/Melisandre.png",
  "salladhor-saan": "/images/house-cards/Salladhor.png",
  patchface: "/images/house-cards/Patchface.png",
  "tywin-lannister": "/images/house-cards/Tywin.png",
  "ser-gregor-clegane": "/images/house-cards/Gregor.png",
  "the-hound": "/images/house-cards/Hound.png",
  "ser-jaime-lannister": "/images/house-cards/Jaime.png",
  "tyrion-lannister": "/images/house-cards/Tyrion.png",
  "ser-kevan-lannister": "/images/house-cards/Kevan.png",
  "cersei-lannister": "/images/house-cards/Cersei.png",
  "eddard-stark": "/images/house-cards/Eddard.png",
  "robb-stark": "/images/house-cards/Robb.png",
  "roose-bolton": "/images/house-cards/Roose.png",
  "greatjon-umber": "/images/house-cards/Greatjon.png",
  "ser-rodrick-cassel": "/images/house-cards/Rodrick.png",
  "the-blackfish": "/images/house-cards/Blackfish.png",
  "catelyn-stark": "/images/house-cards/Catelyn.png",
  "euron-crows-eye": "/images/house-cards/Euron.png",
  "victarion-greyjoy": "/images/house-cards/Victarion.png",
  "balon-greyjoy": "/images/house-cards/Balon.png",
  "theon-greyjoy": "/images/house-cards/Theon.png",
  "asha-greyjoy": "/images/house-cards/Asha.png",
  "dagmar-cleftjaw": "/images/house-cards/Dagmar.png",
  "aeron-damphair": "/images/house-cards/Aeron.png",
  "mace-tyrell": "/images/house-cards/Mace.png",
  "ser-loras-tyrell": "/images/house-cards/Loras.png",
  "ser-garlan-tyrell": "/images/house-cards/Garlan.png",
  "randyll-tarly": "/images/house-cards/Randyll.png",
  "alester-florent": "/images/house-cards/Alester.png",
  "margaery-tyrell": "/images/house-cards/Margaery.png",
  "queen-of-thorns": "/images/house-cards/Queen.png",
  "the-red-viper": "/images/house-cards/RedViper.png",
  "areo-hotah": "/images/house-cards/Areo.png",
  "obara-sand": "/images/house-cards/Obara.png",
  "nymeria-sand": "/images/house-cards/Nymeria.png",
  "arianne-martell": "/images/house-cards/Arianne.png",
  darkstar: "/images/house-cards/DarkStar.png",
  "doran-martell": "/images/house-cards/Doran.png"
};

const TIMELINE_EXTRA_TYPES = new Set<string>([
  "turn-begin",
  "combat-result",
  "winner-declared",
  "westeros-cards-drawn",
  "clash-of-kings-bidding-done",
  "wildling-bidding",
  "march-resolved",
  "raid-done",
  "orders-revealed",
  "player-mustered",
  "consolidate-power-order-resolved",
  "retreat-region-chosen",
  "retreat-casualties-suffered",
  "combat-valyrian-sword-used"
]);

const CONTENT_TYPES: Record<string, string> = {
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".json": "application/json; charset=utf-8",
  ".html": "text/html; charset=utf-8"
};

const metadataCache = new Map<string, DiscoveredRecord>();
const timelineCache = new Map<string, MatchTimelinePayload>();
const MAX_TIMELINE_CACHE = 12;

function getHouseLabel(houseId: string, ingame?: IngameGameState): string {
  if (HOUSE_ZH[houseId]) return HOUSE_ZH[houseId];
  const h = ingame?.game.houses.tryGet(houseId, null);
  return h ? h.name : houseId;
}

function getRegionLabel(regionId: string, ingame?: IngameGameState): string {
  if (REGION_ZH[regionId]) return REGION_ZH[regionId];
  const r = ingame?.world.regions.tryGet(regionId, null);
  return r ? r.name : regionId;
}

function getUnitLabel(unitTypeId: string): string {
  return UNIT_ZH[unitTypeId] ?? unitTypeId;
}

function getOrderLabel(orderIdOrType: string | number | null | undefined): string {
  if (orderIdOrType == null) return "未知指令";
  if (typeof orderIdOrType === "number") {
    const o = orders.tryGet(orderIdOrType, null);
    if (!o) return `指令#${orderIdOrType}`;
    return ORDER_ZH[o.type.id] ?? o.type.name;
  }
  return ORDER_ZH[orderIdOrType] ?? orderIdOrType;
}

function getHouseCardLabel(cardId: string | null | undefined): string {
  if (!cardId) return "无";
  const card: HouseCard | null = allKnownHouseCards.tryGet(cardId, null);
  return card ? `${card.name}(${card.combatStrength})` : cardId;
}

function formatUnitsListZh(units: string[]): string {
  if (units.length === 0) return "0兵力";
  const counts = new Map<string, number>();
  for (const u of units) {
    counts.set(u, (counts.get(u) ?? 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([u, n]) => `${n}${getUnitLabel(u)}`)
    .join("+");
}

function formatLogSummaryZh(data: GameLogData, ingame: IngameGameState): string {
  switch (data.type) {
    case "turn-begin":
      return `第 ${data.turn} 回合开始`;
    case "orders-revealed":
      return `全图指令翻开，进入行动阶段`;
    case "raven-holder-replace-order":
      return `信使渡鸦：${getHouseLabel(data.ravenHolder, ingame)} 将 ${getRegionLabel(data.region, ingame)} 的 ${getOrderLabel(data.originalOrder)} 替换为 ${getOrderLabel(data.newOrder)}`;
    case "raid-done": {
      const raider = getHouseLabel(data.raider, ingame);
      const from = getRegionLabel(data.raiderRegion, ingame);
      if (!data.raidedRegion || !data.raidee) {
        return `${raider} 在 ${from} 执行劫掠（未指定目标）`;
      }
      const raidee = getHouseLabel(data.raidee, ingame);
      const to = getRegionLabel(data.raidedRegion, ingame);
      const orderStr = data.orderRaided != null ? `，摧毁 ${getOrderLabel(data.orderRaided)}` : "";
      const ptStr = data.raiderGainedPowerToken ? "，掠夺权力标记 +1/-1" : "";
      return `${raider} 从 ${from} 劫掠 ${raidee} 的 ${to}${orderStr}${ptStr}`;
    }
    case "march-resolved": {
      const house = getHouseLabel(data.house, ingame);
      const from = getRegionLabel(data.startingRegion, ingame);
      if (data.moves.length === 0) {
        return `${house} 在 ${from} 取消行军（原地待命）`;
      }
      const moveStr = data.moves
        .map(([toId, uList]) => `${getRegionLabel(toId, ingame)}(${formatUnitsListZh(uList)})`)
        .join("、");
      return `${house} 从 ${from} 行军至 ${moveStr}`;
    }
    case "attack": {
      const att = getHouseLabel(data.attacker, ingame);
      const def = data.attacked ? getHouseLabel(data.attacked, ingame) : "中立守军";
      return `⚔️ 爆发战斗：${att}(${formatUnitsListZh(data.units)}) 自 ${getRegionLabel(data.attackingRegion, ingame)} 进攻 ${def} 的 ${getRegionLabel(data.attackedRegion, ingame)}`;
    }
    case "combat-valyrian-sword-used":
      return `🗡️ ${getHouseLabel(data.house, ingame)} 启用瓦雷利亚钢剑${data.forNewTidesOfBattleCard ? "（重抽战斗潮流）" : "（+1 战力）"}`;
    case "combat-result": {
      const att = data.stats[0];
      const def = data.stats[1];
      if (!att || !def) return `战斗结算：${getHouseLabel(data.winner, ingame)} 获胜`;
      const attName = getHouseLabel(att.house, ingame);
      const defName = getHouseLabel(def.house, ingame);
      const winName = getHouseLabel(data.winner, ingame);
      return `🏆 ${getRegionLabel(def.region, ingame)} 决战：${attName}[${getHouseCardLabel(att.houseCard)} ${att.total}力] vs ${defName}[${getHouseCardLabel(def.houseCard)} ${def.total}力] → ${winName} 胜出`;
    }
    case "retreat-region-chosen":
      return `↩️ ${getHouseLabel(data.house, ingame)} 从 ${getRegionLabel(data.regionFrom, ingame)} 撤退至 ${getRegionLabel(data.regionTo, ingame)}`;
    case "retreat-casualties-suffered":
      return `💀 ${getHouseLabel(data.house, ingame)} 撤退时折损 ${formatUnitsListZh(data.units)}`;
    case "killed-after-combat":
      return `💀 战后剑徽伤亡：${getHouseLabel(data.house, ingame)} 损失 ${formatUnitsListZh(data.killed)}`;
    case "immediatly-killed-after-combat": {
      const dead = [...data.killedBecauseWounded, ...data.killedBecauseCantRetreat];
      return `💀 战败立即损兵：${getHouseLabel(data.house, ingame)} 损失 ${formatUnitsListZh(dead)}`;
    }
    case "leave-power-token-choice":
      return data.leftPowerToken
        ? `🪙 ${getHouseLabel(data.house, ingame)} 在 ${getRegionLabel(data.region, ingame)} 留下权力标记巩固控制`
        : `${getHouseLabel(data.house, ingame)} 离开 ${getRegionLabel(data.region, ingame)}（未留权力标记）`;
    case "control-power-token-removed":
      return `${getHouseLabel(data.houseId, ingame)} 在 ${getRegionLabel(data.regionId, ingame)} 的权力标记被移除`;
    case "enemy-port-taken":
      return `⚓ ${getHouseLabel(data.newController, ingame)} 夺取 ${getRegionLabel(data.port, ingame)}（接管 ${data.shipCount} 艘原属 ${getHouseLabel(data.oldController, ingame)} 的战舰）`;
    case "ships-destroyed-by-empty-castle":
      return `⚓ ${getRegionLabel(data.castle, ingame)} 失守，${getHouseLabel(data.house, ingame)} 在 ${getRegionLabel(data.port, ingame)} 的 ${data.shipCount} 艘战舰沉毁`;
    case "order-removed":
      return `${getRegionLabel(data.region, ingame)} 的 ${getOrderLabel(data.order)} 被移除`;
    case "player-mustered": {
      const house = getHouseLabel(data.house, ingame);
      if (data.musterings.length === 0) return `${house} 放弃募兵`;
      const parts: string[] = [];
      for (const [, recs] of data.musterings) {
        for (const r of recs) {
          if (r.from) {
            parts.push(`${getRegionLabel(r.region, ingame)} ${getUnitLabel(r.from)}→${getUnitLabel(r.to)}`);
          } else {
            parts.push(`${getRegionLabel(r.region, ingame)} +1${getUnitLabel(r.to)}`);
          }
        }
      }
      return `🛡️ ${house} 募兵：${parts.join("、")}`;
    }
    case "consolidate-power-order-resolved":
      return `🪙 ${getHouseLabel(data.house, ingame)} 在 ${getRegionLabel(data.region, ingame)} 巩固权力，获得 ${data.powerTokenCount} 枚权力标记`;
    case "westeros-cards-drawn": {
      const cards = data.westerosCardTypes
        .map((id) => WESTEROS_CARD_ZH[id] ?? westerosCardTypes.tryGet(id, null)?.name ?? id)
        .join(" / ");
      return `📜 维斯特洛牌：${cards}${data.addedWildlingStrength > 0 ? `（野人威胁 +${data.addedWildlingStrength}）` : ""}`;
    }
    case "clash-of-kings-bidding-done": {
      const trackName = TRACK_ZH[data.trackerI] ?? `轨道${data.trackerI}`;
      if (data.distributor) {
        return `👑 ${getHouseLabel(data.distributor, ingame)} 裁定【${trackName}】并列顺位`;
      }
      const bids = data.results
        .flatMap(([bid, hs]) => hs.map((h) => `${getHouseLabel(h, ingame)}:${bid}`))
        .join("、");
      return `👑 列王的纷争【${trackName}】暗标竞拍：${bids}`;
    }
    case "clash-of-kings-final-ordering": {
      const trackName = TRACK_ZH[data.trackerI] ?? `轨道${data.trackerI}`;
      return `👑 【${trackName}】最终顺位：${data.finalOrder.map((h) => getHouseLabel(h, ingame)).join(" > ")}`;
    }
    case "wildling-bidding": {
      const bids = data.results
        .flatMap(([bid, hs]) => hs.map((h) => `${getHouseLabel(h, ingame)}:${bid}`))
        .join("、");
      return `🐺 野人入侵（战力 ${data.wildlingStrength}）：${data.nightsWatchVictory ? "守夜人击退！" : "野人突破防线！"} 竞标：${bids}`;
    }
    case "supply-adjusted":
      return `🛢️ 补给等级调整：${data.supplies.map(([h, s]) => `${getHouseLabel(h, ingame)}→${s}`).join("、")}`;
    case "armies-reconciled": {
      const lost = data.armies
        .map(([r, us]) => `${getRegionLabel(r, ingame)}-${formatUnitsListZh(us)}`)
        .join("、");
      return `⚖️ ${getHouseLabel(data.house, ingame)} 因补给限制裁军：${lost || "无"}`;
    }
    case "house-cards-returned":
      return `🃏 ${getHouseLabel(data.house, ingame)} 取回已使用家族卡（共 ${data.houseCards.length} 张）`;
    case "game-of-thrones-power-tokens-gained":
      return `👑 权力的游戏税收：${data.gains.map(([h, g]) => `${getHouseLabel(h, ingame)}+${g}`).join("、")}`;
    case "garrison-removed":
      return `🏰 ${getRegionLabel(data.region, ingame)} 的中立驻军(${data.strength})被击溃`;
    case "garrison-returned":
      return `🏰 ${getRegionLabel(data.region, ingame)} 恢复驻军(${data.strength})`;
    case "tyrion-lannister-house-card-replaced":
      return `🃏 提利昂替换了 ${getHouseLabel(data.affectedHouse, ingame)} 的家族卡 → ${getHouseCardLabel(data.newHouseCard)}`;
    case "tywin-lannister-power-tokens-gained":
      return `🪙 泰温·兰尼斯特胜战额外获得 ${data.powerTokensGained} 枚权力标记`;
    case "patchface-used":
      return `🃏 补丁脸弃掉了 ${getHouseLabel(data.affectedHouse, ingame)} 的 ${getHouseCardLabel(data.houseCard)}`;
    case "doran-used":
      return `📉 道朗·马泰尔将 ${getHouseLabel(data.affectedHouse, ingame)} 降至【${TRACK_ZH[data.influenceTrack] ?? data.influenceTrack}】末位`;
    case "loras-tyrell-attack-order-moved":
      return `⚡ 洛拉斯·提利尔将行军指令推进至 ${getRegionLabel(data.region, ingame)}`;
    case "queen-of-thorns-order-removed":
      return `🌹 荆棘女王移除了 ${getHouseLabel(data.affectedHouse, ingame)} 在 ${getRegionLabel(data.region, ingame)} 的 ${getOrderLabel(data.orderRemoved)}`;
    case "roose-bolton-house-cards-returned":
      return `🃏 卢斯·波顿取回全部已弃家族卡（${data.houseCards.length} 张）`;
    case "renly-baratheon-footman-upgraded-to-knight":
      return `🐎 蓝礼·拜拉席恩将 ${getRegionLabel(data.region, ingame)} 的 1 名步兵晋升为骑士`;
    case "mace-tyrell-footman-killed":
      return `💀 梅斯·提利尔消灭了 ${getRegionLabel(data.region, ingame)} 的 1 名敌方步兵`;
    case "cersei-lannister-order-removed":
      return `🍷 瑟曦移除了 ${getHouseLabel(data.affectedHouse, ingame)} 在 ${getRegionLabel(data.region, ingame)} 的 ${getOrderLabel(data.order)}`;
    case "arianne-martell-prevent-movement":
      return `🐍 亚莲恩·马泰尔阻止了 ${getHouseLabel(data.enemyHouse, ingame)} 进占地区`;
    case "arianne-martell-force-retreat":
      return `🐍 亚莲恩·马泰尔迫使 ${getHouseLabel(data.enemyHouse, ingame)} 撤退`;
    case "bronn-used":
      return `💰 波隆支付 2 枚权力标记消减对手战力`;
    case "beric-dondarrion-used":
      return `🔥 贝里·唐德利恩牺牲 1 名${getUnitLabel(data.casualty)}`;
    case "jon-connington-used":
      return `🐎 琼恩·克林顿在 ${getRegionLabel(data.region, ingame)} 召唤 1 名骑士`;
    case "jon-snow-used":
      return `🐺 琼恩·雪诺调整野人威胁值 ${data.wildlingsStrength >= 0 ? "+" : ""}${data.wildlingsStrength}`;
    case "aeron-damphair-used":
      return `🌊 伊伦·湿发支付 ${data.tokens} 枚权力标记替换出战家族卡`;
    case "ser-gerris-drinkwater-used":
      return `📈 杰里斯·喝水爵士在【${TRACK_ZH[data.influenceTrack] ?? data.influenceTrack}】上升 1 位`;
    case "ser-ilyn-payne-footman-killed":
      return `💀 伊林·派恩斩杀 ${getRegionLabel(data.region, ingame)} 1 名步兵`;
    case "preemptive-raid-units-killed":
      return `🐺 野人【先发制人】：${getHouseLabel(data.house, ingame)} 损失兵力`;
    case "preemptive-raid-track-reduced":
      return `🐺 野人【先发制人】：${getHouseLabel(data.house, ingame)} 在【${TRACK_ZH[data.trackI] ?? data.trackI}】下降 2 位`;
    case "preemptive-raid-wildlings-attack":
      return `🐺 野人【先发制人】触发二次攻势（战力 ${data.wildlingStrength}）`;
    case "massing-on-the-milkwater-house-cards-back":
      return `🐺 守夜人获胜：${getHouseLabel(data.house, ingame)} 取回弃牌堆家族卡`;
    case "massing-on-the-milkwater-house-cards-removed":
      return `🐺 野人【奶水河集结】：${getHouseLabel(data.house, ingame)} 弃掉最高战力家族卡`;
    case "a-king-beyond-the-wall-lowest-reduce-tracks":
      return `🐺 野人【塞外之王】：${getHouseLabel(data.lowestBidder, ingame)} 三条影响力轨道全部垫底`;
    case "a-king-beyond-the-wall-house-reduce-track":
      return `🐺 野人【塞外之王】：${getHouseLabel(data.house, ingame)} 的【${TRACK_ZH[data.trackI] ?? data.trackI}】垫底`;
    case "a-king-beyond-the-wall-highest-top-track":
      return `🐺 守夜人获胜：${getHouseLabel(data.house, ingame)} 登顶【${TRACK_ZH[data.trackI] ?? data.trackI}】`;
    case "mammoth-riders-destroy-units":
      return `🐺 野人【猛犸骑兵】：${getHouseLabel(data.house, ingame)} 损失兵力`;
    case "mammoth-riders-return-card":
      return `🐺 守夜人获胜：${getHouseLabel(data.house, ingame)} 取回 ${getHouseCardLabel(data.houseCard)}`;
    case "the-horde-descends-units-killed":
      return `🐺 野人【大军压境】：${getHouseLabel(data.house, ingame)} 损失兵力`;
    case "crow-killers-knights-replaced":
    case "crow-killers-knights-killed":
    case "crow-killers-footman-upgraded":
      return `🐺 野人【乌鸦杀手】结算：${getHouseLabel(data.house, ingame)}`;
    case "skinchanger-scout-nights-watch-victory":
      return `🐺 守夜人获胜：${getHouseLabel(data.house, ingame)} 返还 ${data.powerToken} 枚权力标记`;
    case "skinchanger-scout-wildling-victory":
      return `🐺 野人【易形斥候】：${data.powerTokensLost.map(([h, p]) => `${getHouseLabel(h, ingame)}-${p}`).join("、")} 权力标记`;
    case "rattleshirts-raiders-nights-watch-victory":
      return `🐺 守夜人获胜：${getHouseLabel(data.house, ingame)} 补给升至 ${data.newSupply}`;
    case "rattleshirts-raiders-wildling-victory":
      return `🐺 野人【叮当衫的掠夺者】：补给降至 ${data.newSupply.map(([h, s]) => `${getHouseLabel(h, ingame)}:${s}`).join("、")}`;
    case "winner-declared":
      return `👑 游戏结束！${getHouseLabel(data.winner, ingame)} 登上铁王座取得最终胜利！`;
    default: {
      const anyData = data as { type: string; house?: string };
      const who = anyData.house ? `${getHouseLabel(anyData.house, ingame)} · ` : "";
      const cardName = WILDLING_CARD_ZH[anyData.type] ?? anyData.type;
      return `${who}${cardName}`;
    }
  }
}

function readJsonSafe<T>(filePath: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
  } catch {
    return null;
  }
}

function findGameFiles(rootDir: string, skipBackups: boolean): string[] {
  if (!fs.existsSync(rootDir)) return [];
  const results: string[] = [];
  const stack: string[] = [rootDir];
  while (stack.length > 0) {
    const dir = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (ent.isDirectory()) {
        if (skipBackups && ent.name.toLowerCase() === "backups") {
          continue;
        }
        stack.push(path.join(dir, ent.name));
      } else if (ent.isFile() && ent.name === "local-entire-game.json") {
        results.push(path.join(dir, ent.name));
      }
    }
  }
  results.sort();
  return results;
}

function sanitizeSlug(raw: string): string {
  const cleaned = raw
    .replace(/[\\/]+/g, "-")
    .replace(/[^a-zA-Z0-9_-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "");
  return cleaned || "root";
}

function humanizeArchiveTitle(relDir: string, playerCount: number, winner: string | null): string {
  if (!relDir || relDir === ".") {
    return `实时存档 (${playerCount}P)`;
  }
  const clean = relDir.replace(/[\\/]+/g, " / ");
  if (winner) {
    return `${clean}`;
  }
  return clean;
}

function extractMtimeKey(filePath: string, metaPath: string | null, chatPath: string | null): string {
  const fStat = fs.statSync(filePath);
  const mStat = metaPath && fs.existsSync(metaPath) ? fs.statSync(metaPath).mtimeMs : 0;
  const cStat = chatPath && fs.existsSync(chatPath) ? fs.statSync(chatPath).mtimeMs : 0;
  return `${fStat.mtimeMs}:${fStat.size}:${mStat}:${cStat}`;
}

function hasUsableChat(chatPath: string | null): boolean {
  if (!chatPath || !fs.existsSync(chatPath)) return false;
  const raw = readJsonSafe<{ rooms?: Record<string, { messages?: unknown[] }> }>(chatPath);
  if (!raw || !raw.rooms) return false;
  return Object.values(raw.rooms).some((r) => Array.isArray(r?.messages) && r.messages.length > 0);
}

function extractCreatedAt(
  meta: Record<string, unknown> | null,
  relPath: string,
  fileStatMtime: Date,
  ingame: IngameGameState
): string {
  if (meta) {
    const candidate = meta.createdAt ?? meta.created_at;
    if (typeof candidate === "string" && candidate.trim()) {
      return candidate;
    }
  }
  const logs = ingame.gameLogManager.logs;
  if (logs.length > 0) {
    const lastTime = logs[logs.length - 1].time;
    if (lastTime instanceof Date && !Number.isNaN(lastTime.getTime()) && lastTime.getFullYear() < 2035) {
      return lastTime.toISOString();
    }
  }
  const dateMatch = relPath.match(/(\d{4}-\d{2}-\d{2})/);
  if (dateMatch) {
    return `${dateMatch[1]}T00:00:00.000Z`;
  }
  return fileStatMtime.toISOString();
}

function extractSeatControllers(
  meta: Record<string, unknown> | null,
  entireGame: EntireGame,
  ingame: IngameGameState,
  houses: string[]
): Record<string, string> {
  const result: Record<string, string> = {};
  const metaCtrl = meta?.seatControllers ?? meta?.seat_controllers;
  if (metaCtrl && typeof metaCtrl === "object" && !Array.isArray(metaCtrl)) {
    for (const [k, v] of Object.entries(metaCtrl as Record<string, unknown>)) {
      if (typeof v === "string") result[k] = v;
    }
  } else if (Array.isArray(metaCtrl)) {
    houses.forEach((hid, idx) => {
      const val = metaCtrl[idx];
      if (typeof val === "string") result[hid] = val;
    });
  }

  for (const [user, player] of ingame.players.entries) {
    const hid = player.house.id;
    if (!result[hid]) {
      result[hid] = user.name || `Seat_${user.id}`;
    }
  }

  for (const hid of houses) {
    if (!result[hid]) {
      const u = entireGame.users.values.find((usr) => usr.id === hid);
      result[hid] = u ? u.name : hid;
    }
  }
  return result;
}

function hasMetaValueTimeline(meta: Record<string, unknown> | null): boolean {
  if (!meta) return false;
  const vt = meta.valueTimeline ?? meta.value_timeline;
  return Array.isArray(vt) && vt.length > 0;
}

function buildMatchRecord(
  id: string,
  source: MatchSource,
  filePath: string,
  relPath: string
): DiscoveredRecord | null {
  const dir = path.dirname(filePath);
  const candidateMeta = path.join(dir, "meta.json");
  const candidateChat = path.join(dir, "chat-history.json");
  const metaPath = fs.existsSync(candidateMeta) ? candidateMeta : null;
  const chatPath = fs.existsSync(candidateChat) ? candidateChat : null;
  const mtimeKey = extractMtimeKey(filePath, metaPath, chatPath);

  const cached = metadataCache.get(filePath);
  if (cached && cached.mtimeKey === mtimeKey && cached.summary.id === id) {
    return cached;
  }

  const raw = readJsonSafe<Record<string, unknown>>(filePath);
  if (!raw || typeof raw !== "object") return null;
  const child = raw.childGameState as { type?: string } | undefined;
  if (!child || child.type !== "ingame") return null;

  let entireGame: EntireGame;
  try {
    entireGame = EntireGame.deserializeFromServer(raw as unknown as Parameters<typeof EntireGame.deserializeFromServer>[0]);
  } catch (err) {
    console.warn(`[ReplayServer] Failed to deserialize ${filePath}:`, (err as Error).message);
    return null;
  }

  const ingame = entireGame.ingameGameState;
  if (!ingame) return null;

  const meta = metaPath ? readJsonSafe<Record<string, unknown>>(metaPath) : null;
  const houses = ingame.game.houses.keys;
  const playerCount = entireGame.gameSettings.playerCount || houses.length;
  const seatControllers = extractSeatControllers(meta, entireGame, ingame, houses);

  const potentialWinners = ingame.game
    .getPotentialWinners()
    .filter((h) => !ingame.isVassalHouse(h));

  const finalStandings: StandingEntry[] = potentialWinners.map((h) => ({
    houseId: h.id,
    name: h.name,
    zhName: getHouseLabel(h.id, ingame),
    color: h.color,
    victoryPoints: ingame.game.getVictoryPoints(h),
    landAreaCount: ingame.game.getTotalControlledLandRegions(h),
    supply: h.supplyLevel,
    powerTokens: h.powerTokens,
    ironThronePos: ingame.game.ironThroneTrack.indexOf(h) + 1
  }));

  let winner: string | null = null;
  if (ingame.childGameState instanceof GameEndedGameState) {
    winner = ingame.childGameState.winner.id;
  } else if (typeof meta?.winner === "string" && meta.winner) {
    winner = meta.winner;
  }

  let winType = "in_progress";
  if (typeof meta?.winType === "string" && meta.winType) {
    winType = meta.winType;
  } else if (ingame.childGameState instanceof CancelledGameState) {
    winType = "cancelled";
  } else if (winner) {
    const winnerHouse = ingame.game.houses.tryGet(winner, null);
    const vp = winnerHouse ? ingame.game.getVictoryPoints(winnerHouse) : 0;
    const needed = ingame.game.victoryPointsCountNeededToWin || 7;
    winType = vp >= needed ? "7_castles" : "round_10";
  }

  const defaultCategory =
    source === "rl"
      ? typeof meta?.mode === "string"
        ? `rl_${meta.mode}`
        : "rl_recorded"
      : source === "archive"
        ? "llm_archive"
        : "live_save";
  const category = typeof meta?.category === "string" && meta.category ? meta.category : defaultCategory;

  const relDir = source === "live" ? "" : path.dirname(relPath);
  const title =
    typeof meta?.title === "string" && meta.title.trim()
      ? meta.title.trim()
      : source === "live"
        ? `实时本地存档 (${playerCount}P)`
        : humanizeArchiveTitle(relDir === "." ? path.basename(dir) : relDir, playerCount, winner);

  const fileStat = fs.statSync(filePath);
  const summary: MatchSummary = {
    id,
    source,
    category,
    title,
    playerCount,
    houses,
    seatControllers,
    winner,
    winType,
    rounds: ingame.game.turn,
    logCount: ingame.gameLogManager.logs.length,
    hasValueTimeline: hasMetaValueTimeline(meta),
    hasChat: hasUsableChat(chatPath),
    finalStandings,
    createdAt: extractCreatedAt(meta, relPath, fileStat.mtime, ingame),
    relPath
  };

  const record: DiscoveredRecord = {
    summary,
    filePath,
    metaPath,
    chatPath,
    mtimeKey
  };
  metadataCache.set(filePath, record);
  return record;
}

function discoverMatches(): DiscoveredRecord[] {
  const discovered: DiscoveredRecord[] = [];
  const usedIds = new Set<string>();

  const allocateId = (baseId: string): string => {
    let candidate = baseId;
    let suffix = 2;
    while (usedIds.has(candidate)) {
      candidate = `${baseId}-${suffix}`;
      suffix++;
    }
    usedIds.add(candidate);
    return candidate;
  };

  // 1. RL Recorded Matches (ai-training/replays/)
  for (const filePath of findGameFiles(REPLAYS_DIR, true)) {
    const relPath = path.relative(REPLAYS_DIR, filePath).replace(/\\/g, "/");
    const relDir = path.dirname(relPath);
    const baseId = `rl--${sanitizeSlug(relDir === "." ? "root" : relDir)}`;
    const rec = buildMatchRecord(allocateId(baseId), "rl", filePath, relPath);
    if (rec) discovered.push(rec);
  }

  // 2. Archived Matches (d:\Desktop\AGOT\match-archives/, ignoring backups)
  for (const filePath of findGameFiles(ARCHIVES_DIR, true)) {
    const relPath = path.relative(ARCHIVES_DIR, filePath).replace(/\\/g, "/");
    const relDir = path.dirname(relPath);
    const baseId = `archive--${sanitizeSlug(relDir === "." ? "root" : relDir)}`;
    const rec = buildMatchRecord(allocateId(baseId), "archive", filePath, relPath);
    if (rec) discovered.push(rec);
  }

  // 3. Live current save (src/server/website-client/local-entire-game.json)
  if (fs.existsSync(LIVE_SAVE_PATH)) {
    const rec = buildMatchRecord(
      allocateId("live--current"),
      "live",
      LIVE_SAVE_PATH,
      "src/server/website-client/local-entire-game.json"
    );
    if (rec) discovered.push(rec);
  }

  discovered.sort((a, b) => {
    const da = Date.parse(a.summary.createdAt) || 0;
    const db = Date.parse(b.summary.createdAt) || 0;
    if (db !== da) return db - da;
    return a.summary.title.localeCompare(b.summary.title);
  });

  return discovered;
}

function getMapVisualConfig(entireGame: EntireGame): { mapImage: string; mapWidth: number; mapHeight: number } {
  const settings = entireGame.gameSettings;
  if (settings.addPortToTheEyrie) {
    return { mapImage: "/images/ffc-eyrie-with-port.jpg", mapWidth: 741, mapHeight: 1378 };
  }
  if (settings.playerCount === 7) {
    return { mapImage: "/images/westeros-7p.jpg", mapWidth: 741, mapHeight: 1378 };
  }
  if (settings.playerCount >= 8) {
    return { mapImage: "/images/westeros-with-essos.jpg", mapWidth: 1204, mapHeight: 1378 };
  }
  return { mapImage: "/images/westeros.jpg", mapWidth: 741, mapHeight: 1378 };
}

function normalizeValueTimeline(
  meta: Record<string, unknown> | null,
  houses: string[]
): NormalizedValuePoint[] {
  if (!meta) return [];
  const rawList = meta.valueTimeline ?? meta.value_timeline;
  if (!Array.isArray(rawList)) return [];

  const metaHouses = Array.isArray(meta.houses)
    ? (meta.houses as unknown[]).filter((x): x is string => typeof x === "string")
    : houses;

  const out: NormalizedValuePoint[] = [];
  rawList.forEach((item, idx) => {
    if (!item || typeof item !== "object") return;
    const rec = item as Record<string, unknown>;
    const houseValues: Record<string, number> = {};

    const rawVals = rec.values ?? rec.houseValues ?? rec.probs ?? rec.value;
    if (Array.isArray(rawVals)) {
      metaHouses.forEach((hid, hIdx) => {
        const v = Number(rawVals[hIdx]);
        if (Number.isFinite(v)) houseValues[hid] = v;
      });
    } else if (rawVals && typeof rawVals === "object") {
      for (const [hid, v] of Object.entries(rawVals as Record<string, unknown>)) {
        const num = Number(v);
        if (Number.isFinite(num)) houseValues[hid] = num;
      }
    }

    if (Object.keys(houseValues).length === 0) return;

    const logIndexRaw = rec.logIndex ?? rec.log_index;
    const roundRaw = rec.round ?? rec.turn;
    const stepRaw = rec.step ?? rec.stepIndex ?? idx;
    const entropyRaw = rec.entropy;

    out.push({
      stepIndex: Number.isFinite(Number(stepRaw)) ? Number(stepRaw) : idx,
      logIndex: logIndexRaw != null && Number.isFinite(Number(logIndexRaw)) ? Number(logIndexRaw) : null,
      round: roundRaw != null && Number.isFinite(Number(roundRaw)) ? Number(roundRaw) : null,
      houseValues,
      entropy: entropyRaw != null && Number.isFinite(Number(entropyRaw)) ? Number(entropyRaw) : undefined
    });
  });

  return out;
}

function parseChatHistory(
  chatPath: string | null,
  entireGame: EntireGame,
  ingame: IngameGameState
): ChatMessageEntry[] {
  if (!chatPath || !fs.existsSync(chatPath)) return [];
  const raw = readJsonSafe<{
    rooms?: Record<
      string,
      {
        messages?: Array<{
          id?: string;
          user_id?: string;
          text?: string;
          created_at?: string;
        }>;
      }
    >;
  }>(chatPath);
  if (!raw || !raw.rooms) return [];

  const userToHouse = new Map<string, string>();
  for (const [user, player] of ingame.players.entries) {
    userToHouse.set(user.id, player.house.id);
  }

  const privateRoomUsers = new Map<string, [string, string]>();
  for (const [u1, inner] of entireGame.privateChatRoomsIds.entries) {
    for (const [u2, roomId] of inner.entries) {
      privateRoomUsers.set(roomId, [u1.id, u2.id]);
    }
  }

  const messages: ChatMessageEntry[] = [];
  for (const [roomId, roomObj] of Object.entries(raw.rooms)) {
    const msgs = roomObj?.messages;
    if (!Array.isArray(msgs) || msgs.length === 0) continue;

    const isPublic = roomId === entireGame.publicChatRoomId || roomId.startsWith("chat-");
    let participants: string[] = [];
    if (!isPublic) {
      const pair = privateRoomUsers.get(roomId);
      if (pair) {
        participants = [
          userToHouse.get(pair[0]) ?? entireGame.users.tryGet(pair[0], null)?.name ?? pair[0],
          userToHouse.get(pair[1]) ?? entireGame.users.tryGet(pair[1], null)?.name ?? pair[1]
        ];
      } else {
        const m = roomId.match(/^private-chat-(.+)-(.+)$/);
        if (m) {
          participants = [
            userToHouse.get(m[1]) ?? entireGame.users.tryGet(m[1], null)?.name ?? m[1],
            userToHouse.get(m[2]) ?? entireGame.users.tryGet(m[2], null)?.name ?? m[2]
          ];
        }
      }
    }

    const roomLabel = isPublic
      ? "公共大厅"
      : participants.length === 2
        ? `私聊: ${getHouseLabel(participants[0], ingame)} ↔ ${getHouseLabel(participants[1], ingame)}`
        : roomId;

    for (const msg of msgs) {
      if (!msg || typeof msg.text !== "string") continue;
      const uid = String(msg.user_id ?? "");
      const usr = entireGame.users.tryGet(uid, null);
      const hid = userToHouse.get(uid) ?? null;
      messages.push({
        id: String(msg.id ?? `${roomId}-${messages.length}`),
        roomId,
        isPublic,
        roomLabel,
        senderUserId: uid,
        senderName: usr?.name ?? (uid ? `Player ${uid}` : "System"),
        senderHouseId: hid,
        participants,
        text: msg.text,
        createdAt: typeof msg.created_at === "string" ? msg.created_at : ""
      });
    }
  }

  messages.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  return messages;
}

function serializeSnapshotToFrame(
  frameIndex: number,
  logIndex: number,
  runningRound: number,
  logData: GameLogData,
  logTime: Date,
  firstOrdersRevealedIndex: number,
  snap: EntireGameSnapshot,
  rm: GameReplayManager,
  ingame: IngameGameState
): TimelineFrame | null {
  const gs = snap.gameSnapshot;
  if (!gs) return null;

  const round = logIndex < firstOrdersRevealedIndex || gs.round === 0 ? runningRound : gs.round;
  const hideUnrevealedOrders = firstOrdersRevealedIndex !== -1 && logIndex < firstOrdersRevealedIndex;

  const regions: FrameRegionState[] = [];
  for (const r of snap.worldSnapshot) {
    if (r.garrison === BLOCKED) continue;
    const liveReg = ingame.world.regions.tryGet(r.id, null);
    if (liveReg?.isBlocked) continue;

    regions.push({
      id: r.id,
      controller: snap.getController(r.id)?.id ?? null,
      controlPowerToken: r.controlPowerToken ?? null,
      garrison: r.garrison ?? 0,
      loyaltyTokens: r.loyaltyTokens ?? 0,
      units: (r.units ?? []).map((u) => ({
        type: u.type,
        house: u.house,
        wounded: Boolean(u.wounded)
      })),
      order: hideUnrevealedOrders ? null : (r.order ? { type: r.order.type, restricted: r.order.restricted } : null)
    });
  }

  const houses: FrameHouseState[] = gs.housesOnVictoryTrack.map((h) => ({
    id: h.id,
    victoryPoints: h.victoryPointsUI ?? h.victoryPoints,
    landAreaCount: h.landAreaCount ?? 0,
    supply: h.supply,
    powerTokens: h.powerTokens,
    isVassal: Boolean(h.isVassal),
    houseCards: h.houseCards.map((hc) => ({ id: hc.id, state: hc.state }))
  }));

  const highlightedRegions: Record<string, string> = Object.fromEntries(
    rm.highlighter.regionsToHighlight.entries
  );
  const arrows: FrameArrow[] = rm.highlighter.marchMarkers.map(([from, m]) => ({
    from,
    to: m.to,
    color: m.color,
    kind: "march"
  }));

  if (logData.type === "retreat-region-chosen" && arrows.length === 0) {
    const color = snap.getHouse(logData.house)?.color ?? "#f59e0b";
    highlightedRegions[logData.regionFrom] = color;
    highlightedRegions[logData.regionTo] = color;
    arrows.push({
      from: logData.regionFrom,
      to: logData.regionTo,
      color,
      kind: "retreat"
    });
  } else if (logData.type === "raid-done" && logData.raidedRegion && arrows.length === 0) {
    arrows.push({
      from: logData.raiderRegion,
      to: logData.raidedRegion,
      color: "#f59e0b",
      kind: "raid"
    });
  }

  let combatDetail: CombatDetail | undefined = undefined;
  if (logData.type === "combat-result" && logData.stats.length >= 2) {
    const att = logData.stats[0];
    const def = logData.stats[1];
    combatDetail = {
      attacker: att.house,
      defender: def.house,
      attackingRegion: att.region,
      defendingRegion: def.region,
      winner: logData.winner,
      attackerCard: att.houseCard ?? null,
      defenderCard: def.houseCard ?? null,
      attackerTotal: att.total,
      defenderTotal: def.total,
      attackerBreakdown: {
        army: att.army,
        armyUnits: [...att.armyUnits],
        woundedUnits: [...(att.woundedUnits ?? [])],
        orderBonus: att.orderBonus,
        support: att.support,
        garrison: att.garrison,
        houseCardStrength: att.houseCardStrength,
        valyrianSteelBlade: att.valyrianSteelBlade,
        tidesOfBattleCard: att.tidesOfBattleCard ?? null
      },
      defenderBreakdown: {
        army: def.army,
        armyUnits: [...def.armyUnits],
        woundedUnits: [...(def.woundedUnits ?? [])],
        orderBonus: def.orderBonus,
        support: def.support,
        garrison: def.garrison,
        houseCardStrength: def.houseCardStrength,
        valyrianSteelBlade: def.valyrianSteelBlade,
        tidesOfBattleCard: def.tidesOfBattleCard ?? null
      }
    };
  }

  return {
    frameIndex,
    logIndex,
    round,
    eventType: logData.type,
    summary: formatLogSummaryZh(logData, ingame),
    timestamp:
      logTime instanceof Date && !Number.isNaN(logTime.getTime())
        ? logTime.toISOString()
        : new Date().toISOString(),
    combatDetail,
    highlights: {
      regions: highlightedRegions,
      arrows
    },
    regions,
    houses,
    tracks: {
      ironThrone: [...gs.ironThroneTrack],
      fiefdoms: [...gs.fiefdomsTrack],
      kingsCourt: [...gs.kingsCourtTrack],
      wildlingStrength: gs.wildlingStrength,
      vsbUsed: Boolean(gs.vsbUsed)
    }
  };
}

function buildMatchTimeline(record: DiscoveredRecord): MatchTimelinePayload {
  const cacheKey = `${record.summary.id}:${record.mtimeKey}`;
  const cached = timelineCache.get(cacheKey);
  if (cached) {
    // Refresh insertion order for LRU behavior
    timelineCache.delete(cacheKey);
    timelineCache.set(cacheKey, cached);
    return cached;
  }

  const raw = readJsonSafe<Record<string, unknown>>(record.filePath);
  if (!raw) {
    throw new Error(`Unable to read save file: ${record.filePath}`);
  }

  const entireGame = EntireGame.deserializeFromServer(
    raw as unknown as Parameters<typeof EntireGame.deserializeFromServer>[0]
  );
  const ingame = entireGame.ingameGameState;
  if (!ingame) {
    throw new Error(`Save file is not in ingame state: ${record.filePath}`);
  }

  const { mapImage, mapWidth, mapHeight } = getMapVisualConfig(entireGame);

  const regionsMeta: Record<string, StaticRegionInfo> = {};
  for (const region of ingame.world.regions.values) {
    const sr = region.staticRegion;
    let polygonPoints = "";
    try {
      const pts = ingame.world.getContinuousBorder(region);
      polygonPoints = pts
        .map((p) => `${Math.round(p.x * 10) / 10},${Math.round(p.y * 10) / 10}`)
        .join(" ");
    } catch {
      polygonPoints = "";
    }

    regionsMeta[region.id] = {
      id: region.id,
      name: sr.name,
      zhName: getRegionLabel(region.id, ingame),
      type: sr.type.id,
      blocked: region.isBlocked,
      castleLevel: sr.castleLevel,
      supplyIcons: sr.supplyIcons,
      crownIcons: sr.crownIcons,
      unitSlot: {
        point: { x: sr.unitSlot.point.x, y: sr.unitSlot.point.y },
        width: sr.unitSlot.width
      },
      orderSlot: { x: sr.orderSlot.x, y: sr.orderSlot.y },
      powerTokenSlot: { x: sr.powerTokenSlot.x, y: sr.powerTokenSlot.y },
      garrisonSlot: { x: sr.unitSlot.point.x, y: sr.unitSlot.point.y },
      nameSlot: { x: sr.nameSlot.x, y: sr.nameSlot.y },
      polygonPoints
    };
  }

  const houseMeta: Record<string, HouseMetaInfo> = {};
  for (const house of ingame.game.houses.values) {
    const cardsMap: Record<string, HouseCardMetaInfo> = {};
    const collectCard = (hc: HouseCard): void => {
      cardsMap[hc.id] = {
        id: hc.id,
        name: hc.name,
        combatStrength: hc.combatStrength,
        swordIcons: hc.swordIcons,
        towerIcons: hc.towerIcons,
        image: HOUSE_CARD_IMAGE_MAP[hc.id] ?? null
      };
    };
    house.houseCards.values.forEach(collectCard);
    house.laterHouseCards?.values.forEach(collectCard);

    houseMeta[house.id] = {
      id: house.id,
      name: house.name,
      zhName: getHouseLabel(house.id, ingame),
      color: house.color,
      highlightColor: house.getHighlightColor(),
      houseCards: cardsMap
    };
  }

  const logs = ingame.gameLogManager.logs;
  // Ensure any house card referenced in combat logs is also present in houseMeta
  for (const entry of logs) {
    if (entry.data.type === "combat-result") {
      for (const s of entry.data.stats) {
        if (s.houseCard && houseMeta[s.house] && !houseMeta[s.house].houseCards[s.houseCard]) {
          const card = allKnownHouseCards.tryGet(s.houseCard, null);
          if (card) {
            houseMeta[s.house].houseCards[card.id] = {
              id: card.id,
              name: card.name,
              combatStrength: card.combatStrength,
              swordIcons: card.swordIcons,
              towerIcons: card.towerIcons,
              image: HOUSE_CARD_IMAGE_MAP[card.id] ?? null
            };
          }
        }
      }
    }
  }

  let rm = ingame.replayManager;
  const firstOrdersRevealedIndex = logs.findIndex((l) => l.data.type === "orders-revealed");

  const includedIndices: number[] = [];
  const seenIdx = new Set<number>();
  const roundAtLog = new Array<number>(logs.length).fill(1);
  let curRound = 1;
  for (let i = 0; i < logs.length; i++) {
    const d = logs[i].data;
    if (d.type === "turn-begin") {
      curRound = d.turn;
    }
    roundAtLog[i] = curRound;
    if ((rm.isModifyingGameLogUI(d) || TIMELINE_EXTRA_TYPES.has(d.type)) && !seenIdx.has(i)) {
      seenIdx.add(i);
      includedIndices.push(i);
    }
  }

  const frames: TimelineFrame[] = [];
  for (const logIndex of includedIndices) {
    try {
      rm.selectLog(logIndex);
    } catch {
      // Upstream GameReplayManager can cache an intermediate seenSnapshot mid-combat
      // (e.g. before loras-tyrell-attack-order-moved). A fresh instance replays cleanly
      // from the nearest orders-revealed snapshot.
      rm = new GameReplayManager(ingame.game);
      try {
        rm.selectLog(logIndex);
      } catch (err2) {
        console.warn(
          `[ReplayServer] Skipping log ${logIndex} (${logs[logIndex].data.type}) in ${record.summary.id}:`,
          (err2 as Error).message
        );
        continue;
      }
    }

    const snap = rm.selectedSnapshot;
    if (!snap) continue;

    const frame = serializeSnapshotToFrame(
      frames.length,
      logIndex,
      roundAtLog[logIndex],
      logs[logIndex].data,
      logs[logIndex].time,
      firstOrdersRevealedIndex,
      snap,
      rm,
      ingame
    );
    if (frame) {
      frames.push(frame);
    }
  }

  // Fallback for brand-new live saves that have not reached Round 1 orders-revealed yet
  if (frames.length === 0) {
    const synthSnap = new EntireGameSnapshot(
      {
        worldSnapshot: ingame.world.getSnapshot(),
        gameSnapshot: ingame.game.getSnapshot()
      },
      ingame
    );
    synthSnap.calculateControllersPerRegion();
    synthSnap.updateBraavosController();
    if (synthSnap.gameSnapshot) {
      synthSnap.gameSnapshot.housesOnVictoryTrack = synthSnap.getVictoryTrack();
    }
    const synthLog: GameLogData = {
      type: "turn-begin",
      turn: Math.max(1, ingame.game.turn)
    };
    const synthFrame = serializeSnapshotToFrame(
      0,
      0,
      Math.max(1, ingame.game.turn),
      synthLog,
      new Date(),
      0,
      synthSnap,
      rm,
      ingame
    );
    if (synthFrame) {
      frames.push(synthFrame);
    }
  }

  const meta = record.metaPath ? readJsonSafe<Record<string, unknown>>(record.metaPath) : null;
  const valueTimeline = normalizeValueTimeline(meta, record.summary.houses);
  const chatMessages = parseChatHistory(record.chatPath, entireGame, ingame);

  const payload: MatchTimelinePayload = {
    match: record.summary,
    mapWidth,
    mapHeight,
    mapImage,
    regions: regionsMeta,
    houseMeta,
    frames,
    meta,
    valueTimeline,
    chatMessages
  };

  if (timelineCache.size >= MAX_TIMELINE_CACHE) {
    const oldestKey = timelineCache.keys().next().value;
    if (oldestKey !== undefined) {
      timelineCache.delete(oldestKey);
    }
  }
  timelineCache.set(cacheKey, payload);
  return payload;
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  const json = JSON.stringify(body);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store"
  });
  res.end(json);
}

function readRequestBody(req: http.IncomingMessage, maxBytes = 1024 * 1024): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    req.on("data", (chunk: Buffer) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error("Request body too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function handleStaticImage(reqPath: string, res: http.ServerResponse): void {
  const rel = reqPath.slice("/images/".length);
  let decoded: string;
  try {
    decoded = decodeURIComponent(rel);
  } catch {
    res.writeHead(400);
    res.end("Bad image path");
    return;
  }

  if (!decoded || decoded.includes("\0")) {
    res.writeHead(400);
    res.end("Invalid path");
    return;
  }

  const rootWithSep = PUBLIC_IMAGES_DIR.endsWith(path.sep)
    ? PUBLIC_IMAGES_DIR
    : PUBLIC_IMAGES_DIR + path.sep;
  const resolved = path.resolve(PUBLIC_IMAGES_DIR, decoded);
  if (!resolved.startsWith(rootWithSep)) {
    res.writeHead(403);
    res.end("Forbidden");
    return;
  }

  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
    res.writeHead(404);
    res.end("Image not found");
    return;
  }

  const ext = path.extname(resolved).toLowerCase();
  const contentType = CONTENT_TYPES[ext] ?? "application/octet-stream";
  res.writeHead(200, {
    "Content-Type": contentType,
    "Cache-Control": "public, max-age=3600"
  });
  fs.createReadStream(resolved).pipe(res);
}

async function handleRecordRequest(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
  let payload: { mode?: unknown; games?: unknown; deterministic?: unknown } = {};
  try {
    const raw = await readRequestBody(req);
    if (raw.trim()) {
      payload = JSON.parse(raw) as typeof payload;
    }
  } catch (err) {
    sendJson(res, 400, { ok: false, error: `Invalid JSON body: ${(err as Error).message}` });
    return;
  }

  const mode = typeof payload.mode === "string" ? payload.mode : "vs_heuristic";
  if (!["vs_heuristic", "vs_macro", "mirror", "vs_random"].includes(mode)) {
    sendJson(res, 400, {
      ok: false,
      error: `Invalid mode '${mode}'. Expected vs_heuristic | vs_macro | mirror | vs_random.`
    });
    return;
  }

  const gamesNum = Number(payload.games ?? 1);
  const games = Number.isInteger(gamesNum) && gamesNum >= 1 && gamesNum <= 20 ? gamesNum : 1;
  const deterministic = Boolean(payload.deterministic);

  if (!fs.existsSync(RECORD_SCRIPT_PATH)) {
    sendJson(res, 501, {
      ok: false,
      error: `Recording script not found at ${RECORD_SCRIPT_PATH}`
    });
    return;
  }

  const args = [
    "ai-training/python/record_matches.py",
    "--mode",
    mode,
    "--games",
    String(games),
    "--json"
  ];
  const defaultCkpt = resolveDefaultRecordCheckpoint();
  if (defaultCkpt) {
    args.push("--checkpoint", defaultCkpt);
  }
  if (deterministic) {
    args.push("--deterministic");
  }

  try {
    const procResult = await new Promise<{ code: number | null; stdout: string; stderr: string }>(
      (resolve, reject) => {
        const child = spawn(PYTHON_EXE, args, {
          cwd: SERVER_ROOT,
          windowsHide: true
        });
        let stdout = "";
        let stderr = "";
        child.stdout.on("data", (d: Buffer) => {
          stdout += d.toString("utf8");
        });
        child.stderr.on("data", (d: Buffer) => {
          stderr += d.toString("utf8");
        });
        child.on("error", reject);
        child.on("close", (code) => resolve({ code, stdout, stderr }));
      }
    );

    if (procResult.code !== 0) {
      sendJson(res, 500, {
        ok: false,
        error: `record_matches.py exited with code ${procResult.code}`,
        stderr: procResult.stderr.slice(-2000),
        stdout: procResult.stdout.slice(-2000)
      });
      return;
    }

    let recorded: unknown = null;
    const trimmedOut = procResult.stdout.trim();
    if (trimmedOut) {
      try {
        recorded = JSON.parse(trimmedOut);
      } catch {
        // Fallback: parse last JSON line if extra log lines preceded it
        const lastLine = trimmedOut.split(/\r?\n/).pop() ?? "";
        try {
          recorded = JSON.parse(lastLine);
        } catch {
          recorded = trimmedOut;
        }
      }
    }

    const matches = discoverMatches().map((r) => r.summary);
    sendJson(res, 200, { ok: true, matches, recorded });
  } catch (err) {
    sendJson(res, 500, {
      ok: false,
      error: `Failed to execute record_matches.py: ${(err as Error).message}`
    });
  }
}

export function createReplayServer(): http.Server {
  return http.createServer((req, res) => {
    const urlObj = new URL(req.url ?? "/", `http://${HOST}:${PORT}`);
    const pathname = urlObj.pathname;

    if (req.method === "GET" && (pathname === "/" || pathname === "/index.html")) {
      if (!fs.existsSync(UI_INDEX_PATH)) {
        res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        res.end(`Missing UI file at ${UI_INDEX_PATH}`);
        return;
      }
      res.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store"
      });
      fs.createReadStream(UI_INDEX_PATH).pipe(res);
      return;
    }

    if (req.method === "GET" && pathname.startsWith("/images/")) {
      handleStaticImage(pathname, res);
      return;
    }

    if (req.method === "GET" && pathname === "/api/matches") {
      try {
        const matches = discoverMatches().map((r) => r.summary);
        sendJson(res, 200, { ok: true, matches });
      } catch (err) {
        sendJson(res, 500, { ok: false, error: (err as Error).message });
      }
      return;
    }

    const timelineMatch = pathname.match(/^\/api\/matches\/([^/]+)\/timeline$/);
    if (req.method === "GET" && timelineMatch) {
      try {
        const id = decodeURIComponent(timelineMatch[1]);
        const discovered = discoverMatches();
        const found = discovered.find((r) => r.summary.id === id);
        if (!found) {
          sendJson(res, 404, { ok: false, error: `Match '${id}' not found` });
          return;
        }
        const timeline = buildMatchTimeline(found);
        sendJson(res, 200, { ok: true, ...timeline });
      } catch (err) {
        sendJson(res, 500, { ok: false, error: (err as Error).message });
      }
      return;
    }

    if (req.method === "POST" && pathname === "/api/record") {
      void handleRecordRequest(req, res);
      return;
    }

    sendJson(res, 404, { ok: false, error: `Not found: ${req.method} ${pathname}` });
  });
}

if (require.main === module) {
  const server = createReplayServer();
  server.listen(PORT, HOST, () => {
    console.log(`[ReplayStudio] Listening on http://${HOST}:${PORT}`);
    console.log(`[ReplayStudio] Scanning RL replays : ${REPLAYS_DIR}`);
    console.log(`[ReplayStudio] Scanning Archives   : ${ARCHIVES_DIR}`);
    console.log(`[ReplayStudio] Live save path      : ${LIVE_SAVE_PATH}`);
  });

  const shutdown = (): void => {
    server.close(() => {
      process.exit(0);
    });
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}
