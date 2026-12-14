/* Lapis Studio — chessground + chess.js over a JSON WebSocket.
   No bundler, no Node build: both libraries are ES modules from jsDelivr. */

let Chessground;
let Chess;
try {
  // Both packages publish named exports (no default).
  ({ Chessground } = await import("https://cdn.jsdelivr.net/npm/chessground@9.1.1/+esm"));
  ({ Chess } = await import("https://cdn.jsdelivr.net/npm/chess.js@1.0.0/+esm"));
} catch (err) {
  const board = document.getElementById("board");
  if (board) {
    board.innerHTML = `<div style="display:grid;place-items:center;height:100%;padding:24px;
      text-align:center;color:#e0a0a0;font:13px/1.6 system-ui">
      Could not load Chessground / chess.js from the CDN.<br>
      Check your network connection and reload.</div>`;
  }
  throw err;
}

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PIECE_VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const INITIAL_COUNT = { p: 8, n: 2, b: 2, r: 2, q: 1, k: 1 };
const GLYPH = {
  white: { p: "♙", n: "♘", b: "♗", r: "♖", q: "♕", k: "♔" },
  black: { p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚" },
};
const FEN_PRESETS = {
  start: START_FEN,
  kqvk: "8/8/8/8/8/8/4k3/6KQ w - - 0 1",
  lucena: "1K1k4/1P6/8/8/8/8/6r1/R7 w - - 0 1",
  philidor: "4k3/8/8/8/8/8/4r3/4K2R w - - 0 1",
  tactical: "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
};

const OPENINGS = {
  "e4": "King's Pawn",
  "e4 c5": "Sicilian Defence",
  "e4 c5 Nf3": "Sicilian, Open",
  "e4 c5 Nf3 d6": "Sicilian, Najdorf",
  "e4 c5 Nf3 Nc6": "Sicilian, Old Sicilian",
  "e4 e5": "Open Game",
  "e4 e5 Nf3": "King's Knight Opening",
  "e4 e5 Nf3 Nc6": "Open Game",
  "e4 e5 Nf3 Nc6 Bb5": "Ruy López",
  "e4 e5 Nf3 Nc6 Bc4": "Italian Game",
  "e4 e5 Nf3 Nf6": "Petrov Defence",
  "e4 e6": "French Defence",
  "e4 c6": "Caro-Kann Defence",
  "e4 d5": "Scandinavian Defence",
  "e4 d6": "Pirc Defence",
  "e4 g6": "Modern Defence",
  "e4 Nf6": "Alekhine Defence",
  "d4": "Queen's Pawn",
  "d4 d5": "Closed Game",
  "d4 d5 c4": "Queen's Gambit",
  "d4 d5 c4 e6": "Queen's Gambit Declined",
  "d4 d5 c4 c6": "Slav Defence",
  "d4 Nf6": "Indian Defence",
  "d4 Nf6 c4": "Indian Game",
  "d4 Nf6 c4 g6": "King's Indian Defence",
  "d4 Nf6 c4 e6": "Nimzo-Indian Defence",
  "d4 f5": "Dutch Defence",
  "c4": "English Opening",
  "Nf3": "Réti Opening",
  "g3": "King's Fianchetto",
  "b3": "Larsen Opening",
  "f4": "Bird Opening",
};

const els = {
  topCkpt: $("#topCkpt"), topReload: $("#topReload"),
  connDot: $("#connDot"), connText: $("#connText"),
  importBtn: $("#importBtn"), flipBtn: $("#flipBtn"),
  soundBtn: $("#soundBtn"), helpBtn: $("#helpBtn"),
  evalWhite: $("#evalWhite"), evalScore: $("#evalScore"),
  topDot: $("#topDot"), topName: $("#topName"), topMaterial: $("#topMaterial"),
  topClock: $("#topClock"),
  bottomDot: $("#bottomDot"), bottomName: $("#bottomName"),
  bottomMaterial: $("#bottomMaterial"), bottomClock: $("#bottomClock"),
  board: $("#board"), promo: $("#promo"), gameOver: $("#gameOver"),
  overTitle: $("#overTitle"), overReason: $("#overReason"),
  overNewGame: $("#overNewGame"), boardBusy: $("#boardBusy"),
  turnText: $("#turnText"), modeText: $("#modeText"), liveBtn: $("#liveBtn"),
  moveCount: $("#moveCount"),
  dockTabs: $("#dockTabs"),
  mEval: $("#mEval"), tbBadge: $("#tbBadge"), infiniteToggle: $("#infiniteToggle"),
  moveNowBtn: $("#moveNowBtn"), mDepth: $("#mDepth"), mNodes: $("#mNodes"),
  mNps: $("#mNps"), mTbhits: $("#mTbhits"), pvLine: $("#pvLine"),
  gameModeSeg: $("#gameModeSeg"), colorRow: $("#colorRow"), colorSeg: $("#colorSeg"),
  syzygyToggle: $("#syzygyToggle"), tbStatus: $("#tbStatus"),
  startGameBtn: $("#startGameBtn"), budgetHint: $("#budgetHint"),
  moveList: $("#moveList"), openingName: $("#openingName"),
  navStart: $("#navStart"), navPrev: $("#navPrev"), navNext: $("#navNext"),
  navEnd: $("#navEnd"), playFlipBtn: $("#playFlipBtn"),
  analyzeBtn: $("#analyzeBtn"), resignBtn: $("#resignBtn"), copyBtn: $("#copyBtn"),
  budgetSeg: $("#budgetSeg"),
  timeInput: $("#timeInput"), timeRange: $("#timeRange"), timeChips: $("#timeChips"),
  simsInput: $("#simsInput"), simsRange: $("#simsRange"), simsChips: $("#simsChips"),
  clockMin: $("#clockMin"), clockInc: $("#clockInc"), clockChips: $("#clockChips"),
  moveNowBtn2: $("#moveNowBtn2"),
  ckptSelect: $("#ckptSelect"), multipvSelect: $("#multipvSelect"),
  searchModeSelect: $("#searchModeSelect"),
  batchInput: $("#batchInput"), batchRange: $("#batchRange"),
  cpuctInput: $("#cpuctInput"), treeReuseToggle: $("#treeReuseToggle"),
  engineSummary: $("#engineSummary"),
  overlayArrow: $("#overlayArrow"), overlayCoords: $("#overlayCoords"),
  overlayMaterial: $("#overlayMaterial"),
  fenInput: $("#fenInput"), fenPresets: $("#fenPresets"), loadFenBtn: $("#loadFenBtn"),
  pgnInput: $("#pgnInput"), loadPgnBtn: $("#loadPgnBtn"),
  boardModeSeg: $("#boardModeSeg"), boardStartBtn: $("#boardStartBtn"),
  boardFlipBtn: $("#boardFlipBtn"), boardResetBtn: $("#boardResetBtn"),
  toast: $("#toast"), helpModal: $("#helpModal"), closeHelp: $("#closeHelp"),
};

const TIME_MIN = 0.05;
const TIME_MAX = 30;
const SIMS_MIN = 1;
const SIMS_MAX = 50000;

const ui = {
  gameMode: "hve",
  colorChoice: "white",
  budgetMode: "time",
  time: 0.3,
  sims: 200,
  clockMin: 3,
  clockInc: 2,
  syzygy: true,
  syzygyAvailable: false,
  syzygyPath: "",
  orientation: "white",
  sound: true,
  arrow: true,
  coords: true,
  material: true,
  ws: null,
  connected: false,
  everConnected: false,
  reconnectDelay: 500,
  state: null,
  engine: null,
  options: {},
  multipv: 1,
  checkpoints: [],
  viewIndex: 0,
  liveIndex: 0,
  thinking: false,
  gameOver: false,
  result: null,
  reason: null,
  lastInfo: null,
  pvPreview: null,
  pendingPromo: null,
  infinite: false,
  toastTimer: null,
  clockSnapshot: null,
};

/* ------------------------------------------------------------------ board ---- */
let cg = null;
try {
  cg = Chessground(els.board, {
    fen: START_FEN,
    orientation: "white",
    coordinates: true,
    animation: { enabled: true, duration: 160 },
    highlight: { lastMove: true, check: true },
    draggable: { showGhost: true, deleteOnDropOff: false },
    selectable: { enabled: true },
    movable: { free: false, showDests: true, color: "white", dests: new Map(),
      events: { after: onBoardMove } },
    drawable: { enabled: true, visible: true, autoShapes: [] },
  });
} catch (err) {
  els.board.innerHTML = `<div style="display:grid;place-items:center;height:100%;
    color:#e0a0a0;font:13px system-ui">Board initialisation failed: ${String(err)}</div>`;
}

function state() { return ui.state; }

function liveFen() {
  const s = state();
  if (!s) return START_FEN;
  const moves = s.moves || [];
  if (ui.viewIndex <= 0) return s.start_fen || START_FEN;
  return moves[Math.min(ui.viewIndex, moves.length) - 1]?.fen || s.fen || START_FEN;
}

function viewFen() {
  if (ui.pvPreview) return ui.pvPreview;
  return liveFen();
}

function fenTurn(fen) {
  return fen.split(" ")[1] === "b" ? "black" : "white";
}

function buildDests(fen) {
  const map = new Map();
  try {
    const game = new Chess(fen);
    for (const move of game.moves({ verbose: true })) {
      const list = map.get(move.from) || [];
      if (!list.includes(move.to)) list.push(move.to);
      map.set(move.from, list);
    }
  } catch { /* an invalid FEN simply has no moves */ }
  return map;
}

function canHumanMove(fen) {
  const s = state();
  if (!s || ui.gameOver) return false;
  if (ui.viewIndex !== ui.liveIndex || ui.pvPreview) return false;
  const turn = fenTurn(fen);
  return (s.players || {})[turn] === "human";
}

function syncBoard() {
  if (!cg) return;
  const fen = viewFen();
  const s = state();
  const last = !ui.pvPreview && ui.viewIndex > 0
    ? (s?.moves || [])[ui.viewIndex - 1] : null;
  const turn = fenTurn(fen);
  const movable = canHumanMove(fen);
  let check = false;
  try { check = new Chess(fen).isCheck(); } catch { check = false; }

  cg.set({
    fen,
    orientation: ui.orientation,
    coordinates: ui.coords,
    turnColor: turn,
    lastMove: last ? [last.uci.slice(0, 2), last.uci.slice(2, 4)] : [],
    check,
    movable: {
      color: movable ? (s?.mode === "analysis" ? "both" : turn) : undefined,
      dests: movable ? buildDests(fen) : new Map(),
      showDests: true,
    },
  });
  updateArrow();
  updateChrome();
}

function onBoardMove(orig, dest) {
  if (!canHumanMove(viewFen())) { syncBoard(); return; }
  let game;
  try { game = new Chess(viewFen()); } catch { syncBoard(); return; }
  const piece = game.get(orig);
  const promotes = piece?.type === "p" && (dest[1] === "8" || dest[1] === "1") &&
    game.moves({ verbose: true }).some(
      (m) => m.from === orig && m.to === dest && m.promotion);
  if (promotes) {
    ui.pendingPromo = { orig, dest };
    showPromotion(piece.color);
    return;
  }
  submitMove(`${orig}${dest}`);
}

function submitMove(uci) {
  if (!send({ type: "human_move", uci })) syncBoard();
}

/* -------------------------------------------------------------- promotion ---- */
function showPromotion(color) {
  const side = color === "b" ? "black" : "white";
  for (const button of els.promo.querySelectorAll("button[data-piece]")) {
    button.textContent = GLYPH[side][button.dataset.piece];
  }
  els.promo.classList.remove("hidden");
}

function hidePromotion(resync = true) {
  ui.pendingPromo = null;
  els.promo.classList.add("hidden");
  if (resync) syncBoard();
}

els.promo.addEventListener("click", (event) => {
  if (event.target === els.promo) { hidePromotion(); return; }
  const button = event.target.closest("button[data-piece]");
  if (!button || !ui.pendingPromo) return;
  const { orig, dest } = ui.pendingPromo;
  const promotion = button.dataset.piece;
  ui.pendingPromo = null;
  els.promo.classList.add("hidden");
  submitMove(`${orig}${dest}${promotion}`);
});

/* --------------------------------------------------------------- game over ---- */
function showGameOver() {
  if (!ui.gameOver) { els.gameOver.classList.add("hidden"); return; }
  const s = state() || {};
  const human = s.human_color || "white";
  const draw = ui.result === "1/2-1/2";
  let title = "Draw";
  if (!draw) {
    if (s.mode === "analysis") {
      title = ui.result === "1-0" ? "White wins" : "Black wins";
    } else if (s.players?.white === "engine" && s.players?.black === "engine") {
      title = ui.result === "1-0" ? "Lapis (white) wins" : "Lapis (black) wins";
    } else {
      const won = (ui.result === "1-0" && human === "white") ||
                  (ui.result === "0-1" && human === "black");
      title = won ? "You win" : "Lapis wins";
    }
  }
  els.overTitle.textContent = title;
  els.overReason.textContent = ui.reason ? `by ${ui.reason}` : (ui.result || "");
  els.gameOver.classList.remove("hidden");
}

function hideGameOver() { els.gameOver.classList.add("hidden"); }

/* ------------------------------------------------------------------- state ---- */
function onState(message) {
  const s = { ...message, moves: Array.isArray(message.moves) ? message.moves : [] };
  ui.state = s;
  ui.liveIndex = s.moves.length;
  ui.viewIndex = ui.liveIndex;
  ui.pvPreview = null;
  ui.gameOver = !!s.game_over || !!s.result;
  ui.result = s.result || null;
  ui.reason = s.reason || null;
  ui.thinking = false;
  ui.lastInfo = null;
  if (s.mode === "analysis") {
    // keep the current orientation on an analysis board
  } else {
    ui.orientation = s.human_color === "black" ? "black" : "white";
  }
  ui.clockSnapshot = snapshotClocks(s);
  hidePromotion(false);
  hideGameOver();
  if (ui.gameOver) showGameOver();
  renderMoves();
  syncBoard();
  clearTelemetry();
  if (message.engine) { ui.engine = message.engine; applyEngineState(); }
  if (Array.isArray(message.checkpoints)) setCheckpoints(message.checkpoints);
  if (message.options) { ui.options = message.options; applyEngineState(); }
  if (message.syzygy !== undefined) {
    ui.syzygy = !!message.syzygy;
    updateSyzygyUI();
  }
}

function absorbMove(message) {
  if (!ui.state) { onState(message); return; }
  const moves = Array.isArray(message.moves) ? message.moves : ui.state.moves;
  ui.state = { ...ui.state, ...message, moves };
  ui.liveIndex = moves.length;
  ui.viewIndex = ui.liveIndex;
  ui.pvPreview = null;
  ui.gameOver = !!message.game_over || !!message.result;
  ui.result = message.result || null;
  ui.reason = message.reason || null;
  ui.lastInfo = null;
  ui.clockSnapshot = snapshotClocks(ui.state);
  renderMoves();
  syncBoard();
  if (ui.gameOver) showGameOver();
}

function onMove(message) {
  playSound(classifySan(message.san));
  absorbMove(message);
}

function onBestmove(message) {
  if (message.analysis) {
    if (message.info) applyInfo({ ...message.info, fen: message.fen, turn: message.turn });
    return;
  }
  playSound(classifySan(message.san));
  absorbMove(message);
}

function onGameOver(message) {
  if (ui.state) ui.state = { ...ui.state, ...message };
  ui.gameOver = true;
  ui.thinking = false;
  ui.result = message.result || null;
  ui.reason = message.reason || null;
  showGameOver();
  updateChrome();
}

/* -------------------------------------------------------------- telemetry ---- */
function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const n = Number(value);
  if (Math.abs(n) >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 0 : 1)}M`;
  if (Math.abs(n) >= 1_000) return `${(n / 1_000).toFixed(n >= 10_000 ? 0 : 1)}k`;
  return String(Math.round(n));
}

function evaluation(info) {
  if (!info) return null;
  const sign = info.turn === "black" ? -1 : 1;
  const cp = Number.isFinite(info.cp) ? info.cp * sign : null;
  const mate = Number.isFinite(info.mate) ? info.mate * sign : null;
  if (info.tbhits && cp !== null) {
    return { fraction: cp > 0 ? 0.995 : cp < 0 ? 0.005 : 0.5,
      text: cp > 0 ? "TB Win" : cp < 0 ? "TB Loss" : "TB Draw" };
  }
  if (mate !== null) {
    return { fraction: mate > 0 ? 0.995 : 0.005,
      text: `${mate > 0 ? "" : "-"}M${Math.abs(mate)}` };
  }
  if (cp !== null) {
    const fraction = Math.min(0.98, Math.max(0.02, 1 / (1 + Math.exp(-0.00368208 * cp))));
    const pawns = cp / 100;
    return { fraction, text: `${pawns > 0 ? "+" : ""}${pawns.toFixed(1)}` };
  }
  return null;
}

function updateEvalBar(fraction, text) {
  const pct = Math.max(0, Math.min(1, fraction)) * 100;
  els.evalWhite.style.height = `${pct}%`;
  els.evalScore.textContent = text;
  els.mEval.textContent = text;
}

function pvToTokens(fen, pv) {
  if (!fen || !Array.isArray(pv) || pv.length === 0) return [];
  let game;
  try { game = new Chess(fen); } catch { return []; }
  const out = [];
  let previous = null;
  for (const uci of pv.slice(0, 14)) {
    let move;
    const before = game.moveNumber();
    const color = game.turn();
    try {
      move = game.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        promotion: uci.length > 4 ? uci[4] : undefined,
      });
    } catch { break; }
    if (!move) break;
    out.push({
      san: move.san,
      num: color === "w" || previous !== "w" ? before : null,
      ellipsis: color === "b" && previous !== "w",
      fen: game.fen(),
    });
    previous = color;
  }
  return out;
}

function renderPV(info) {
  const lines = Array.isArray(info?.lines) && info.lines.length ? info.lines : [info];
  const rows = [];
  for (const line of lines) {
    const tokens = pvToTokens(info?.fen, line?.pv);
    if (tokens.length === 0) continue;
    const view = evaluation({ ...info, ...line });
    const html = [];
    for (const token of tokens) {
      if (token.num) {
        html.push(`<span class="pvnum">${token.num}${token.ellipsis ? "..." : "."}</span>`);
      }
      html.push(`<span class="pvply" data-fen="${token.fen}">${token.san}</span>`);
    }
    rows.push(`<div class="pv-row"><span class="pv-eval">${view ? view.text : ""}</span>`
      + `<span class="pv-moves">${html.join(" ")}</span></div>`);
  }
  if (rows.length === 0) {
    els.pvLine.innerHTML = `<span class="pv-empty">waiting for a search…</span>`;
    return;
  }
  els.pvLine.innerHTML = rows.join("");
}

els.pvLine.addEventListener("click", (event) => {
  const span = event.target.closest(".pvply");
  if (!span) return;
  const fen = span.dataset.fen;
  ui.pvPreview = ui.pvPreview === fen ? null : fen;
  for (const other of els.pvLine.querySelectorAll(".pvply")) {
    other.classList.toggle("pvactive", ui.pvPreview && other.dataset.fen === fen);
  }
  syncBoard();
});

function applyInfo(info) {
  ui.lastInfo = info;
  if (info.depth !== undefined) els.mDepth.textContent = String(info.depth);
  if (info.nodes !== undefined) els.mNodes.textContent = formatNumber(info.nodes);
  if (info.nps !== undefined) els.mNps.textContent = formatNumber(info.nps);
  els.mTbhits.textContent = info.tbhits !== undefined ? String(info.tbhits) : "0";
  els.tbBadge.classList.toggle("hidden", !info.tbhits);
  const evalState = evaluation(info);
  if (evalState) updateEvalBar(evalState.fraction, evalState.text);
  renderPV(info);
  updateArrow();
}

function clearTelemetry() {
  els.mDepth.textContent = "—";
  els.mNodes.textContent = "—";
  els.mNps.textContent = "—";
  els.mTbhits.textContent = "0";
  els.mEval.textContent = "0.0";
  els.pvLine.innerHTML = `<span class="pv-empty">waiting for a search…</span>`;
  els.tbBadge.classList.add("hidden");
  updateEvalBar(0.5, "0.0");
  if (cg) cg.setAutoShapes([]);
}

function updateArrow() {
  if (!cg) return;
  const info = ui.lastInfo;
  if (!ui.arrow || !info || !Array.isArray(info.pv) || info.pv.length === 0 ||
      info.fen !== viewFen()) {
    cg.setAutoShapes([]);
    return;
  }
  const uci = info.pv[0];
  cg.setAutoShapes([{ orig: uci.slice(0, 2), dest: uci.slice(2, 4), brush: "blue" }]);
}

/* ------------------------------------------------------------------- moves ---- */
function openingName(moves) {
  if (!moves || moves.length === 0) return "Starting position";
  const sans = moves.map((m) => m.san);
  let name = "";
  for (let i = 1; i <= sans.length; i += 1) {
    const key = sans.slice(0, i).join(" ");
    if (OPENINGS[key]) name = OPENINGS[key];
  }
  if (sans[sans.length - 1]?.includes("#")) return `${name || "Game"} · checkmate`;
  return name || "Unknown opening";
}

function renderMoves() {
  const moves = ui.state?.moves || [];
  ui.liveIndex = moves.length;
  els.moveCount.textContent = `${moves.length} ${moves.length === 1 ? "ply" : "plies"}`;
  els.openingName.textContent = openingName(moves);

  if (moves.length === 0) {
    els.moveList.innerHTML = `<div class="empty">No moves yet.</div>`;
    return;
  }
  const rows = [];
  for (let i = 0; i < moves.length; i += 2) {
    const number = i / 2 + 1;
    rows.push(`<div class="mv-row"><span class="mv-num">${number}.</span>`
      + cell(moves, i) + cell(moves, i + 1) + "</div>");
  }
  els.moveList.innerHTML = rows.join("");
  const current = els.moveList.querySelector(".mv-cell.current");
  if (current) current.scrollIntoView({ block: "nearest" });
}

function cell(moves, index) {
  if (index >= moves.length) return `<span class="mv-cell empty"></span>`;
  const cls = index + 1 === ui.viewIndex ? " current" : "";
  return `<button class="mv-cell${cls}" data-ply="${index + 1}">${moves[index].san}</button>`;
}

els.moveList.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-ply]");
  if (!button) return;
  goToPly(Number(button.dataset.ply));
});

function goToPly(index) {
  ui.pvPreview = null;
  ui.viewIndex = Math.max(0, Math.min(ui.liveIndex, index));
  renderMoves();
  syncBoard();
  if (ui.lastInfo) updateArrow();
}

/* -------------------------------------------------------------- clock ticks ---- */
function snapshotClocks(s) {
  if (!s || !s.clocks) return null;
  return {
    white: Number(s.clocks.white) || 0,
    black: Number(s.clocks.black) || 0,
    turn: s.turn || "white",
    ts: performance.now(),
    running: !ui.gameOver && s.settings?.mode === "clock",
  };
}

function formatClock(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const s = Math.max(0, seconds);
  const minutes = Math.floor(s / 60);
  const rest = s % 60;
  return `${minutes}:${rest.toFixed(1).padStart(4, "0")}`;
}

function currentClocks() {
  const snap = ui.clockSnapshot;
  if (!snap) return null;
  const clocks = { white: snap.white, black: snap.black };
  if (snap.running) {
    const elapsed = (performance.now() - snap.ts) / 1000;
    clocks[snap.turn] = Math.max(0, clocks[snap.turn] - elapsed);
  }
  return clocks;
}

setInterval(() => {
  if (!ui.state || ui.state.settings?.mode !== "clock") return;
  const clocks = currentClocks();
  if (!clocks) return;
  const s = state();
  const topColor = ui.orientation === "white" ? "black" : "white";
  const bottomColor = ui.orientation === "white" ? "white" : "black";
  paintClock(els.topClock, clocks[topColor]);
  paintClock(els.bottomClock, clocks[bottomColor]);
  if (s && ui.clockSnapshot) ui.clockSnapshot.running = !ui.gameOver;
}, 200);

function paintClock(el, seconds) {
  el.textContent = formatClock(seconds);
  el.classList.toggle("low", seconds < 20);
  el.classList.toggle("flagged", seconds <= 0);
}

/* ------------------------------------------------------------------ chrome ---- */
function playerName(color) {
  const s = state();
  if (!s) return color === "white" ? "White" : "Black";
  if ((s.players || {})[color] === "engine") return "Lapis";
  if (s.mode === "analysis") return color === "white" ? "White" : "Black";
  return "You";
}

function materialInfo(fen) {
  let counts = {};
  try {
    const game = new Chess(fen);
    for (const row of game.board()) {
      for (const piece of row) {
        if (!piece) continue;
        const key = `${piece.color}${piece.type}`;   // chess.js uses "w"/"b"
        counts[key] = (counts[key] || 0) + 1;
      }
    }
  } catch { return null; }
  const code = (color) => (color === "white" ? "w" : "b");
  const value = (color) => Object.entries(INITIAL_COUNT).reduce((sum, [type, start]) => {
    const present = counts[`${code(color)}${type}`] || 0;
    return sum + PIECE_VALUE[type] * present;
  }, 0);
  const captured = (color) => Object.entries(INITIAL_COUNT).flatMap(([type, start]) => {
    const missing = Math.max(0, start - (counts[`${code(color)}${type}`] || 0));
    return Array(missing).fill(GLYPH[color][type]);
  });
  return { diff: value("white") - value("black"), whiteCaptured: captured("black"),
    blackCaptured: captured("white") };
}

function renderMaterial() {
  if (!ui.material) {
    els.topMaterial.textContent = "";
    els.bottomMaterial.textContent = "";
    return;
  }
  const info = materialInfo(viewFen());
  if (!info) return;
  const topColor = ui.orientation === "white" ? "black" : "white";
  const bottomColor = ui.orientation === "white" ? "white" : "black";
  paintMaterial(els.topMaterial, info, topColor);
  paintMaterial(els.bottomMaterial, info, bottomColor);
}

function paintMaterial(el, info, color) {
  const captured = color === "white" ? info.whiteCaptured : info.blackCaptured;
  const diff = color === "white" ? info.diff : -info.diff;
  const glyphs = captured.slice(0, 8).map(
    (g) => `<span class="mpiece">${g}</span>`).join("");
  el.innerHTML = glyphs + (diff > 0 ? `+${diff}` : "");
}

function updateChrome() {
  const s = state();
  const live = ui.viewIndex === ui.liveIndex && !ui.pvPreview;
  els.liveBtn.classList.toggle("hidden", live);
  els.boardBusy.classList.toggle("hidden", !ui.thinking);
  els.turnText.classList.toggle("thinking", ui.thinking);

  const topColor = ui.orientation === "white" ? "black" : "white";
  const bottomColor = ui.orientation === "white" ? "white" : "black";
  els.topName.textContent = playerName(topColor);
  els.bottomName.textContent = playerName(bottomColor);
  els.topDot.classList.toggle("white", topColor === "white");
  els.topDot.classList.toggle("black", topColor === "black");
  els.bottomDot.classList.toggle("white", bottomColor === "white");
  els.bottomDot.classList.toggle("black", bottomColor === "black");
  renderMaterial();

  if (s) {
    const clockMode = s.settings?.mode === "clock";
    els.topClock.classList.toggle("hidden", !clockMode);
    els.bottomClock.classList.toggle("hidden", !clockMode);
  }

  if (!s) { els.turnText.textContent = "waiting for the engine"; return; }
  if (ui.gameOver) {
    els.turnText.textContent = ui.result === "1/2-1/2" ? "draw"
      : `${ui.result === "1-0" ? "white" : "black"} wins`;
  } else if (ui.pvPreview) {
    els.turnText.textContent = "PV preview";
  } else if (!live) {
    els.turnText.textContent = `move ${ui.viewIndex} / ${ui.liveIndex}`;
  } else if (ui.thinking) {
    els.turnText.textContent = s.mode === "analysis" ? "Lapis is evaluating" : "Lapis is thinking";
  } else {
    els.turnText.textContent = `${s.turn || "white"} to move`;
  }

  const spec = s.players || {};
  if (s.mode === "analysis") els.modeText.textContent = "analysis board";
  else if (spec.white === "engine" && spec.black === "engine") els.modeText.textContent = "Lapis vs Lapis";
  else els.modeText.textContent = `human (${
    s.human_color}) vs Lapis`;

  const infinite = ui.infinite || s.settings?.mode === "infinite";
  els.moveNowBtn.classList.toggle("hidden", !(ui.thinking && infinite));
  els.infiniteToggle.checked = ui.infinite;
}

/* ------------------------------------------------------------------- sound ---- */
let audio = null;

function audioContext() {
  if (!audio) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    audio = new Ctx();
  }
  if (audio.state === "suspended") audio.resume();
  return audio;
}

function beep(freq, delay, duration, type = "sine", volume = 0.045) {
  const ctx = audioContext();
  if (!ctx) return;
  const start = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, start);
  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.exponentialRampToValueAtTime(volume, start + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
  osc.connect(gain).connect(ctx.destination);
  osc.start(start);
  osc.stop(start + duration + 0.02);
}

function classifySan(san) {
  if (!san) return "move";
  if (san.includes("#")) return "end";
  if (san.includes("+")) return "check";
  if (san.startsWith("O-O")) return "castle";
  if (san.includes("x")) return "capture";
  return "move";
}

function playSound(kind) {
  if (!ui.sound) return;
  try {
    if (kind === "capture") {
      beep(210, 0, 0.07, "square", 0.035);
      beep(150, 0.035, 0.1, "triangle", 0.03);
    } else if (kind === "castle") {
      beep(340, 0, 0.06, "triangle", 0.04);
      beep(460, 0.06, 0.08, "triangle", 0.04);
    } else if (kind === "check") {
      beep(720, 0, 0.07, "sine", 0.045);
      beep(940, 0.07, 0.09, "sine", 0.04);
    } else if (kind === "end") {
      beep(523, 0, 0.12, "triangle", 0.05);
      beep(392, 0.13, 0.14, "triangle", 0.045);
      beep(262, 0.28, 0.24, "sine", 0.045);
    } else {
      beep(520, 0, 0.05, "triangle", 0.035);
      beep(300, 0.02, 0.06, "sine", 0.025);
    }
  } catch { /* audio is a nicety, never fatal */ }
}

/* --------------------------------------------------------------- websocket ---- */
function send(message) {
  if (!ui.ws || ui.ws.readyState !== WebSocket.OPEN) {
    showToast("Engine is not connected yet", true);
    return false;
  }
  ui.ws.send(JSON.stringify(message));
  return true;
}

function setConnection(kind) {
  ui.connected = kind === "online";
  els.connDot.classList.remove("online", "offline", "reconnecting");
  if (kind === "online") els.connDot.classList.add("online");
  else if (kind === "reconnecting") els.connDot.classList.add("reconnecting");
  else if (kind === "offline") els.connDot.classList.add("offline");
  els.connText.textContent = kind === "online" ? "engine online"
    : kind === "reconnecting" ? "reconnecting…"
    : kind === "connecting" ? "connecting" : "engine offline";
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${proto}://${location.host}/ws`);
  ui.ws = socket;

  socket.addEventListener("open", () => {
    ui.reconnectDelay = 500;
    ui.everConnected = true;
    setConnection("online");
  });
  socket.addEventListener("message", (event) => {
    let message;
    try { message = JSON.parse(event.data); } catch { return; }
    handleMessage(message);
  });
  socket.addEventListener("close", () => {
    setConnection(ui.everConnected ? "reconnecting" : "offline");
    ui.thinking = false;
    updateChrome();
    syncBoard();
    setTimeout(connect, ui.reconnectDelay);
    ui.reconnectDelay = Math.min(ui.reconnectDelay * 1.7, 8000);
  });
  socket.addEventListener("error", () => socket.close());
}

function handleMessage(message) {
  switch (message.type) {
    case "ready": {
      setConnection("online");
      if (message.engine) ui.engine = message.engine;
      if (message.options) ui.options = message.options;
      setCheckpoints(message.checkpoints || []);
      applyEngineState();
      if (message.state) {
        onState(message.state);
        adoptGameBudget(message.state.settings);
      }
      break;
    }
    case "state":
      onState(message);
      if (message.engine) { ui.engine = message.engine; applyEngineState(); }
      break;
    case "move":
      onMove(message);
      break;
    case "bestmove":
      onBestmove(message);
      break;
    case "info":
      applyInfo(message);
      break;
    case "status": {
      ui.thinking = !!message.thinking;
      updateChrome();
      syncBoard();
      break;
    }
    case "game_over":
      onGameOver(message);
      break;
    case "options":
      if (message.options) ui.options = message.options;
      if (message.engine) ui.engine = message.engine;
      if (Array.isArray(message.checkpoints)) setCheckpoints(message.checkpoints);
      applyEngineState();
      if (Array.isArray(message.notes) && message.notes.length) {
        showToast(message.notes[message.notes.length - 1].replace("info string ", ""));
      }
      break;
    case "checkpoints":
      setCheckpoints(message.checkpoints || []);
      break;
    case "error":
      showToast(message.message || "engine error", true);
      break;
    case "pong":
      break;
    default:
      break;
  }
}

function showToast(message, error = false) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  els.toast.classList.toggle("error", !!error);
  clearTimeout(ui.toastTimer);
  ui.toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 3200);
}

/* ------------------------------------------------------------------ engine ---- */
function basename(path) {
  return String(path || "").split("/").pop();
}

function setCheckpoints(list, current) {
  const chosen = current || ui.options.checkpoint || ui.engine?.ckpt || "";
  ui.checkpoints = Array.isArray(list) ? list : [];
  const html = ui.checkpoints.map(
    (path) => `<option value="${path}">${basename(path)}</option>`).join("");
  els.topCkpt.innerHTML = html;
  els.ckptSelect.innerHTML = html;
  const target = ui.checkpoints.find((p) => p === chosen)
    || ui.checkpoints.find((p) => basename(p) === basename(chosen));
  if (target) {
    els.topCkpt.value = target;
    els.ckptSelect.value = target;
    ui.options.checkpoint = target;
  }
}

function applyEngineState() {
  const engine = ui.engine || {};
  const options = ui.options || {};
  const ckpt = options.checkpoint || engine.ckpt || "";
  if (ckpt) {
    ui.options.checkpoint = ckpt;
    for (const select of [els.topCkpt, els.ckptSelect]) {
      if (select && [...select.options].some((o) => o.value === ckpt)) select.value = ckpt;
    }
  }
  if (engine.search) els.searchModeSelect.value = engine.search;
  if (engine.batch_size !== undefined) setBatch(Number(engine.batch_size), false);
  if (engine.cpuct !== undefined) els.cpuctInput.value = engine.cpuct;
  const lines = Number(engine.multipv ?? options.multipv ?? ui.multipv);
  if (Number.isFinite(lines)) {
    ui.multipv = Math.max(1, Math.min(10, Math.round(lines)));
    els.multipvSelect.value = String(ui.multipv);
  }
  if (engine.tree_reuse !== undefined) els.treeReuseToggle.checked = !!engine.tree_reuse;
  const tb = engine.syzygy || {};
  ui.syzygyAvailable = !!tb.available;
  ui.syzygyPath = tb.path || "";
  updateSyzygyUI();
  els.engineSummary.textContent = `${engine.search || "batched"} search · batch ${
    engine.batch_size ?? 16} · cpuct ${Number(engine.cpuct ?? 1.5).toFixed(2)} · ${
    ui.multipv} line${ui.multipv === 1 ? "" : "s"} · reuse ${
    engine.tree_reuse === false ? "off" : "on"}`;
}

function updateSyzygyUI() {
  els.syzygyToggle.disabled = !ui.syzygyAvailable;
  els.syzygyToggle.checked = ui.syzygy && ui.syzygyAvailable;
  els.tbStatus.textContent = ui.syzygyAvailable
    ? "3–5 piece WDL + DTZ" : "no tables found";
}

function setOption(name, value) {
  send({ type: "set_option", name, value: String(value) });
}

let optionTimers = {};
function debounceOption(name, value, delay = 320) {
  clearTimeout(optionTimers[name]);
  optionTimers[name] = setTimeout(() => setOption(name, value), delay);
}

/* -------------------------------------------------------------- budget UI ---- */
function logToValue(pos) {
  if (ui.budgetMode === "sims") {
    return Math.round(SIMS_MIN * Math.pow(SIMS_MAX / SIMS_MIN, pos / 1000));
  }
  return TIME_MIN * Math.pow(TIME_MAX / TIME_MIN, pos / 1000);
}

function valueToLog(value) {
  if (ui.budgetMode === "sims") {
    const v = Math.max(SIMS_MIN, Math.min(SIMS_MAX, value));
    return 1000 * Math.log(v / SIMS_MIN) / Math.log(SIMS_MAX / SIMS_MIN);
  }
  const v = Math.max(TIME_MIN, Math.min(TIME_MAX, value));
  return 1000 * Math.log(v / TIME_MIN) / Math.log(TIME_MAX / TIME_MIN);
}

function setTime(value, fromSlider = false) {
  ui.time = Math.max(TIME_MIN, Math.min(TIME_MAX, Number(value)));
  els.timeInput.value = ui.time.toFixed(ui.time < 1 ? 2 : 1);
  if (!fromSlider) els.timeRange.value = valueToLog(ui.time);
  markChip(els.timeChips, "time", ui.time);
  updateBudgetHint();
}

function setSims(value, fromSlider = false) {
  ui.sims = Math.max(SIMS_MIN, Math.min(SIMS_MAX, Math.round(Number(value))));
  els.simsInput.value = String(ui.sims);
  if (!fromSlider) els.simsRange.value = valueToLog(ui.sims);
  markChip(els.simsChips, "sims", ui.sims);
  updateBudgetHint();
}

function setBatch(value, propagate = true) {
  const size = Math.max(1, Math.min(256, Math.round(Number(value) || 1)));
  els.batchInput.value = String(size);
  els.batchRange.value = String(size);
  if (propagate) debounceOption("BatchSize", size);
}

function updateClockChips() {
  const text = `${ui.clockMin}+${ui.clockInc}`;
  for (const button of els.clockChips.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.clock === text);
  }
  updateBudgetHint();
}

function markChip(container, key, value) {
  for (const button of container.querySelectorAll("button")) {
    button.classList.toggle("active", Number(button.dataset[key]) === value);
  }
}

function updateBudgetHint() {
  const hint = ui.budgetMode === "time" ? `${ui.time.toFixed(ui.time < 1 ? 2 : 1)} s / move`
    : ui.budgetMode === "sims" ? `${ui.sims} sims`
    : ui.budgetMode === "clock" ? `${ui.clockMin}+${ui.clockInc}`
    : "infinite";
  els.budgetHint.textContent = hint;
}

function setBudgetMode(mode) {
  ui.budgetMode = mode;
  for (const button of els.budgetSeg.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.budgetMode === mode);
  }
  for (const body of $$(".budget-body")) {
    body.classList.toggle("hidden", body.dataset.budget !== mode);
  }
  updateBudgetHint();
}

function budgetPayload() {
  if (ui.budgetMode === "sims") return { mode: "sims", sims: ui.sims };
  if (ui.budgetMode === "clock") {
    return { mode: "clock", tc_base: ui.clockMin * 60, tc_inc: ui.clockInc };
  }
  if (ui.budgetMode === "infinite") return { mode: "infinite" };
  return { mode: "time", movetime: ui.time };
}

function adoptGameBudget(settings) {
  if (!settings) return;
  if (settings.mode === "clock") {
    ui.clockMin = Number(settings.tc_base) >= 60 ? Number(settings.tc_base) / 60 : 3;
    ui.clockInc = Number(settings.tc_inc) || 0;
    els.clockMin.value = String(ui.clockMin);
    els.clockInc.value = String(ui.clockInc);
    updateClockChips();
  } else if (settings.mode === "sims") {
    setSims(settings.sims);
  } else if (settings.mode === "time") {
    setTime(settings.movetime);
  }
}

/* ---------------------------------------------------------------- controls ---- */
function newGame(fen = null) {
  if (!ui.ws || ui.ws.readyState !== WebSocket.OPEN) {
    showToast("Engine is not connected yet", true);
    return;
  }
  hidePromotion(false);
  hideGameOver();
  send({
    type: "new_game",
    game_mode: ui.gameMode,
    color: ui.colorChoice,
    budget: budgetPayload(),
    fen,
    syzygy: ui.syzygy && ui.syzygyAvailable,
  });
}

els.startGameBtn.addEventListener("click", () => newGame());
els.overNewGame.addEventListener("click", () => newGame());

els.gameModeSeg.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-game-mode]");
  if (!button) return;
  setGameMode(button.dataset.gameMode);
});

els.boardModeSeg.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-game-mode]");
  if (!button) return;
  setGameMode(button.dataset.gameMode);
});

function setGameMode(mode) {
  ui.gameMode = mode;
  for (const seg of [els.gameModeSeg, els.boardModeSeg]) {
    for (const b of seg.querySelectorAll("button")) {
      b.classList.toggle("active", b.dataset.gameMode === mode);
    }
  }
  els.colorRow.classList.toggle("hidden", mode !== "hve");
}

els.boardStartBtn.addEventListener("click", () => {
  const fen = els.fenInput.value.trim();
  let startFen = null;
  if (fen) {
    try { new Chess(fen); startFen = fen; } catch {
      showToast("That FEN is not valid", true);
      return;
    }
  }
  newGame(startFen);
});

els.colorSeg.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-color]");
  if (!button) return;
  ui.colorChoice = button.dataset.color;
  for (const b of els.colorSeg.querySelectorAll("button")) {
    b.classList.toggle("active", b === button);
  }
});

els.syzygyToggle.addEventListener("change", () => {
  if (els.syzygyToggle.checked && !ui.syzygyAvailable) {
    els.syzygyToggle.checked = false;
    showToast("No Syzygy tables found next to the engine", true);
    return;
  }
  ui.syzygy = els.syzygyToggle.checked;
  setOption("SyzygyPath", ui.syzygy ? (ui.syzygyPath || "assets/syzygy") : "");
});

els.budgetSeg.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-budget-mode]");
  if (!button) return;
  setBudgetMode(button.dataset.budgetMode);
});

els.timeRange.addEventListener("input", () => setTime(logToValue(els.timeRange.value), true));
els.timeInput.addEventListener("change", () => setTime(els.timeInput.value));
els.timeChips.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-time]");
  if (button) setTime(button.dataset.time);
});

els.simsRange.addEventListener("input", () => setSims(logToValue(els.simsRange.value), true));
els.simsInput.addEventListener("change", () => setSims(els.simsInput.value));
els.simsChips.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-sims]");
  if (button) setSims(button.dataset.sims);
});

els.clockMin.addEventListener("change", () => {
  ui.clockMin = Math.max(0.5, Math.min(60, Number(els.clockMin.value) || 3));
  els.clockMin.value = String(ui.clockMin);
  updateClockChips();
});
els.clockInc.addEventListener("change", () => {
  ui.clockInc = Math.max(0, Math.min(30, Number(els.clockInc.value) || 0));
  els.clockInc.value = String(ui.clockInc);
  updateClockChips();
});
els.clockChips.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-clock]");
  if (!button) return;
  const [min, inc] = button.dataset.clock.split("+").map(Number);
  ui.clockMin = min;
  ui.clockInc = inc;
  els.clockMin.value = String(min);
  els.clockInc.value = String(inc);
  updateClockChips();
});

els.topCkpt.addEventListener("change", () => {
  setOption("Checkpoint", els.topCkpt.value);
});
els.ckptSelect.addEventListener("change", () => {
  setOption("Checkpoint", els.ckptSelect.value);
});
els.topReload.addEventListener("click", () => {
  const value = els.topCkpt.value || ui.options.checkpoint;
  if (value) setOption("Checkpoint", value);
});

els.searchModeSelect.addEventListener("change", () => {
  setOption("SearchMode", els.searchModeSelect.value);
});
els.multipvSelect.addEventListener("change", () => {
  ui.multipv = Math.max(1, Math.min(10, Number(els.multipvSelect.value) || 1));
  els.multipvSelect.value = String(ui.multipv);
  setOption("MultiPV", ui.multipv);
  showToast(`MultiPV: ${ui.multipv} line${ui.multipv === 1 ? "" : "s"}`);
  analyzeCurrent();
});
els.batchRange.addEventListener("input", () => setBatch(els.batchRange.value, false));
els.batchRange.addEventListener("change", () => setBatch(els.batchRange.value, true));
els.batchInput.addEventListener("change", () => setBatch(els.batchInput.value, true));
els.cpuctInput.addEventListener("change", () => {
  const value = Math.max(0.1, Math.min(5, Number(els.cpuctInput.value) || 1.5));
  els.cpuctInput.value = value.toFixed(2);
  debounceOption("Cpuct", value, 420);
});
els.treeReuseToggle.addEventListener("change", () => {
  setOption("TreeReuse", els.treeReuseToggle.checked ? "true" : "false");
});

els.overlayArrow.addEventListener("change", () => {
  ui.arrow = els.overlayArrow.checked;
  updateArrow();
});
els.overlayCoords.addEventListener("change", () => {
  ui.coords = els.overlayCoords.checked;
  syncBoard();
});
els.overlayMaterial.addEventListener("change", () => {
  ui.material = els.overlayMaterial.checked;
  renderMaterial();
});

els.flipBtn.addEventListener("click", flipBoard);
els.playFlipBtn.addEventListener("click", flipBoard);
els.boardFlipBtn.addEventListener("click", flipBoard);

function flipBoard() {
  if (!cg) return;
  ui.orientation = ui.orientation === "white" ? "black" : "white";
  cg.toggleOrientation();
  updateChrome();
}

els.liveBtn.addEventListener("click", () => goToPly(ui.liveIndex));
els.navStart.addEventListener("click", () => goToPly(0));
els.navPrev.addEventListener("click", () => goToPly(ui.viewIndex - 1));
els.navNext.addEventListener("click", () => goToPly(ui.viewIndex + 1));
els.navEnd.addEventListener("click", () => goToPly(ui.liveIndex));

function analyzeNow() {
  if (!ui.state) return;
  const infinite = ui.infinite || ui.budgetMode === "infinite";
  send({
    type: "analyze",
    fen: viewFen(),
    budget: budgetPayload(),
    infinite,
  });
  if (infinite) ui.infinite = true;
  updateChrome();
}

els.analyzeBtn.addEventListener("click", analyzeNow);

function analyzeCurrent() {
  const s = ui.state;
  if (!s || ui.gameOver || ui.thinking) return;
  const ready = s.mode === "analysis" || (s.players || {})[s.turn] === "human";
  if (ready) analyzeNow();
}

els.moveNowBtn.addEventListener("click", () => send({ type: "stop" }));
els.moveNowBtn2.addEventListener("click", () => send({ type: "stop" }));

els.infiniteToggle.addEventListener("change", () => {
  ui.infinite = els.infiniteToggle.checked;
  if (ui.infinite) {
    send({ type: "analyze", fen: viewFen(), infinite: true, budget: budgetPayload() });
  } else {
    send({ type: "stop", infinite: false });
  }
  updateChrome();
});

els.resignBtn.addEventListener("click", () => {
  if (!ui.state || ui.gameOver) return;
  if (ui.state.mode === "analysis") {
    showToast("Nothing to resign on an analysis board");
    return;
  }
  if (window.confirm("Resign this game?")) send({ type: "resign" });
});

els.copyBtn.addEventListener("click", async () => {
  if (!ui.state) return;
  let pgn = "";
  try {
    const game = new Chess(ui.state.start_fen || START_FEN);
    for (const move of ui.state.moves || []) {
      game.move({
        from: move.uci.slice(0, 2),
        to: move.uci.slice(2, 4),
        promotion: move.uci.length > 4 ? move.uci[4] : undefined,
      });
    }
    game.header("Site", "Lapis Studio");
    pgn = game.pgn({ maxWidth: 72, newline: "\n" });
  } catch {
    pgn = (ui.state.moves || []).map((m) => m.san).join(" ");
  }
  try {
    await navigator.clipboard.writeText(pgn);
    showToast("PGN copied to clipboard");
  } catch {
    showToast("Clipboard unavailable", true);
  }
});

/* --------------------------------------------------------------- tabs/FEN ---- */
els.dockTabs.addEventListener("click", (event) => {
  const tab = event.target.closest("button[data-tab]");
  if (!tab) return;
  activateTab(tab.dataset.tab);
});

function activateTab(name) {
  for (const tab of els.dockTabs.querySelectorAll("button[data-tab]")) {
    tab.classList.toggle("active", tab.dataset.tab === name);
  }
  for (const panel of $$(".panel[data-panel]")) {
    panel.classList.toggle("hidden", panel.dataset.panel !== name);
  }
}

els.importBtn.addEventListener("click", () => {
  activateTab("board");
  els.fenInput.focus();
});

els.fenPresets.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-fen]");
  if (!button) return;
  els.fenInput.value = FEN_PRESETS[button.dataset.fen] || START_FEN;
});

els.loadFenBtn.addEventListener("click", () => {
  const fen = els.fenInput.value.trim() || START_FEN;
  try { new Chess(fen); } catch {
    showToast("That FEN is not valid", true);
    return;
  }
  newGame(fen);
});

els.loadPgnBtn.addEventListener("click", () => {
  const pgn = els.pgnInput.value.trim();
  if (!pgn) { showToast("Paste a PGN first", true); return; }
  send({ type: "load_pgn", pgn });
});

els.boardResetBtn.addEventListener("click", () => newGame(START_FEN));

/* ------------------------------------------------------------------ sound ---- */
function toggleSound() {
  ui.sound = !ui.sound;
  els.soundBtn.classList.toggle("on", ui.sound);
  els.soundBtn.textContent = ui.sound ? "Sound" : "Muted";
}

els.soundBtn.addEventListener("click", toggleSound);

/* ------------------------------------------------------------------ modal ---- */
function toggleHelp(show) {
  els.helpModal.classList.toggle("hidden", show === undefined
    ? !els.helpModal.classList.contains("hidden") : !show);
}
els.helpBtn.addEventListener("click", () => toggleHelp());
els.closeHelp.addEventListener("click", () => toggleHelp(false));
els.helpModal.addEventListener("click", (event) => {
  if (event.target === els.helpModal) toggleHelp(false);
});

/* -------------------------------------------------------------- shortcuts ---- */
document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea, select")) return;
  if (event.key === "ArrowLeft") {
    event.preventDefault(); goToPly(ui.viewIndex - 1);
  } else if (event.key === "ArrowRight") {
    event.preventDefault(); goToPly(ui.viewIndex + 1);
  } else if (event.key === "Home") {
    event.preventDefault(); goToPly(0);
  } else if (event.key === "End") {
    event.preventDefault(); goToPly(ui.liveIndex);
  } else if (event.key === " ") {
    event.preventDefault();
    els.infiniteToggle.checked = !els.infiniteToggle.checked;
    els.infiniteToggle.dispatchEvent(new Event("change"));
  } else if (event.key.toLowerCase() === "f") {
    flipBoard();
  } else if (event.key.toLowerCase() === "m") {
    toggleSound();
  } else if (event.key === "?") {
    toggleHelp();
  } else if (event.key === "Escape") {
    if (ui.pendingPromo) hidePromotion();
    else toggleHelp(false);
  }
});

/* ----------------------------------------------------------------- initial ---- */
setTime(ui.time);
setSims(ui.sims);
setBatch(16, false);
setBudgetMode("time");
updateClockChips();
updateSyzygyUI();
syncBoard();
setConnection("connecting");
connect();
