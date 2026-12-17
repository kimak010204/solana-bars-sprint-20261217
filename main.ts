// Regime-gated score-tilted basket for hourly Solana bars.
// Self-contained agent-fun/bars-replay/v1 bot: reads hello/batch/done JSON lines on
// stdin, writes exactly one reply line per batch on stdout. Deterministic: no clock,
// no randomness, no environment, no network, no file access.
//
// Idea: hold the whole universe as a basket, tilted by a smoothed blend of
// multi-horizon momentum (volatility normalised), trend, a pullback bonus for
// assets dipping below their short EMA while their medium trend is intact, and
// a penalty for parabolic extension. Total exposure is scaled by a market
// regime gate (breadth above the 24h EMA + basket/anchor drift), smoothed
// between rebalances, so the bot sits mostly in cash in a falling tape and is
// near fully invested in a rising one. Rebalance every 8 bars, only when
// weights move materially; a wide disaster stop is checked every bar. Sells
// never fund buys in the same reply: if a material buy was cash-trimmed, one
// buy-only follow-up runs next bar, when the sell proceeds have landed.

import { createInterface } from 'node:readline';

// ---- tunable parameters -----------------------------------------------------
const PARAMS = {
  rebalanceEvery: 8, // bars between scheduled rebalances
  topN: 7, // maximum names held by target weights (full basket when invested)
  maxWeight: 0.24, // per-asset target cap (hard cap is 0.25)
  minDelta: 0.03, // ignore target-vs-current weight moves below this (of equity)
  stopLoss: -0.09, // disaster stop only: tight stops/trails whipsaw hourly
  cooldownBars: 12, // bars a stopped-out symbol stays out of the target set
  exposureStepUp: 0.38, // max exposure increase per scheduled rebalance
  exposureStepDown: 0.28, // max exposure decrease per scheduled rebalance
  maxSlippageBps: 250,
  // exposure by regime score (see regimeExposure)
  exposureBear: 0.15,
  exposureWeak: 0.35,
  exposureNeutral: 0.60,
  exposureBull: 0.92,
  exposureStrong: 0.97,
};

// ---- wire types (erasable TypeScript only) ----------------------------------
type U64 = string;
interface HelloSymbol { symbol: string; mint: string; price_scale: number; qty_scale: number }
interface Hello {
  type: 'hello'; protocol: string; seed: U64; symbols: HelloSymbol[];
  capital: { quote: string; quote_scale: number; quote_units: U64 };
  bar_interval: string; first_close_ms: number;
  caps: { max_open_positions: number; max_orders_per_bar: number; max_weight_bps: number; shorts: boolean; leverage: boolean };
  fees: { fee_bps: number; slippage_bps: number; min_notional_quote_units: U64 };
  latency_bars: number; warmup_bars?: number;
}
interface Bar { symbol: string; t: number; o: U64; h: U64; l: U64; c: U64; v: U64 | null; o_depth: U64[]; c_depth: U64[] }
interface Position { symbol: string; qty: U64; cost_quote_units: U64 }
interface Account { cash_quote_units: U64; positions: Position[]; equity_quote_units: U64 }
interface Batch { type: 'batch'; seq: number; t: number; bars: Bar[]; fills: unknown[]; account: Account }
interface Done { type: 'done'; seq: number; reason: string; account: Account }
type Order =
  | { side: 'buy'; client_id: string; symbol: string; notional_quote_units: U64; max_slippage_bps: number }
  | { side: 'sell'; client_id: string; symbol: string; qty: U64; max_slippage_bps: number };

// ---- small numeric helpers --------------------------------------------------
function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}
function retAt(closes: number[], horizon: number): number | null {
  const n = closes.length;
  if (n < 2) return null;
  const h = Math.min(horizon, n - 1);
  const past = closes[n - 1 - h];
  if (!(past > 0)) return null;
  return closes[n - 1] / past - 1;
}
function ema(closes: number[], span: number): number {
  const n = closes.length;
  const k = 2 / (span + 1);
  let e = closes[Math.max(0, n - span * 3)];
  for (let i = Math.max(0, n - span * 3) + 1; i < n; i++) e += k * (closes[i] - e);
  return e;
}
function hourlyVol(closes: number[], window: number): number {
  const n = closes.length;
  const m = Math.min(window, n - 1);
  if (m < 3) return 0.008;
  let mean = 0;
  const rs: number[] = [];
  for (let i = n - m; i < n; i++) {
    const r = Math.log(closes[i] / closes[i - 1]);
    rs.push(r);
    mean += r;
  }
  mean /= rs.length;
  let varSum = 0;
  for (const r of rs) varSum += (r - mean) * (r - mean);
  return clamp(Math.sqrt(varSum / rs.length), 0.0025, 0.03);
}
function rsi(closes: number[], window: number): number {
  const n = closes.length;
  const m = Math.min(window, n - 1);
  if (m < 3) return 50;
  let gain = 0;
  let loss = 0;
  for (let i = n - m; i < n; i++) {
    const d = closes[i] / closes[i - 1] - 1;
    if (d > 0) gain += d; else loss -= d;
  }
  if (loss === 0) return 100;
  if (gain === 0) return 0;
  return 100 - 100 / (1 + gain / loss);
}

// ---- bot state ---------------------------------------------------------------
let hello: Hello | null = null;
const scales = new Map<string, HelloSymbol>();
const history = new Map<string, number[]>(); // closes, in USDC per unit
const cooldownUntil = new Map<string, number>();
let orderCounter = 0;
let pendingRebalanceSeq = -1; // seq at which to run a follow-up rebalance
let pendingBuyOnly = false; // follow-up only deploys landed sell proceeds
let anchorSeq = -1; // first scheduled rebalance seq (set once trading opens)

interface Scored { symbol: string; score: number; ret12: number; ret24: number; above24: boolean }
const smoothedScore = new Map<string, number>();
let exposureState = -1; // smoothed target exposure, -1 before first rebalance

function scoreSymbol(symbol: string): Scored | null {
  const closes = history.get(symbol);
  if (!closes || closes.length < 2) return null;
  const last = closes[closes.length - 1];
  const vol = hourlyVol(closes, 24);
  const r3 = retAt(closes, 3) ?? 0;
  const r6 = retAt(closes, 6) ?? r3;
  const r12 = retAt(closes, 12) ?? r6;
  const r24 = retAt(closes, 24) ?? r12;
  // Momentum, volatility-normalised so calm assets are not drowned out by memes.
  // Longer horizons dominate: 3h noise mostly churns fees at hourly latency.
  const momRaw = 0.15 * r3 + 0.35 * r6 + 0.5 * r12;
  const mom = clamp(momRaw / (vol * 3.4), -2.2, 2.2);
  const trend = clamp(r24 / (vol * 4.5), -1.6, 1.6);
  const aboveTrend = clamp((last / ema(closes, 24) - 1) / (vol * 2.4), -1.2, 1.2);
  // Pullback: below the short EMA is a dip to buy only if the medium trend is
  // not broken; a deep fall in a broken trend is a falling knife, penalised.
  const dist = last / ema(closes, 12) - 1;
  let pull = 0;
  if (dist < 0) {
    const depth = -dist;
    if (r24 > -0.03) pull = clamp(depth / (vol * 2.6), 0, 0.9);
    else pull = -clamp((depth - 0.015) / (vol * 2.2), 0, 1.0);
  } else if (dist > 0.03) {
    pull = -clamp((dist - 0.03) / (vol * 2.4), 0, 0.8); // parabolic extension
  }
  const r = rsi(closes, 14);
  let rsiTerm = 0;
  if (r < 36) rsiTerm = ((36 - r) / 36) * 0.7; // oversold bounce potential
  else if (r > 72) rsiTerm = -((r - 72) / 28) * 0.6; // overbought fade
  // Very short burst: a sharp 3h spike usually mean-reverts next hours.
  const burst = r3 > 0.06 ? -clamp((r3 - 0.06) / 0.06, 0, 0.6) : 0;
  const rawScore = 1.25 * mom + 0.6 * trend + 0.45 * aboveTrend + 0.5 * pull + 0.35 * rsiTerm + burst;
  // Smooth scores across bars: hourly ranks flip on noise, and every flip
  // that trades pays ~30bps round trip plus a bar of latency.
  const prev = smoothedScore.get(symbol);
  const score = prev === undefined ? rawScore : prev + 0.35 * (rawScore - prev);
  smoothedScore.set(symbol, score);
  return { symbol, score, ret12: r12, ret24: r24, above24: last > ema(closes, 24) };
}

function regimeExposure(scored: Scored[]): number {
  if (scored.length === 0) return PARAMS.exposureNeutral;
  let breadth = 0;
  let sum12 = 0;
  let sum24 = 0;
  let anchorSum = 0;
  let anchorN = 0;
  for (const s of scored) {
    if (s.above24) breadth++;
    sum12 += s.ret12;
    sum24 += s.ret24;
    if (s.symbol === 'SOL' || s.symbol === 'WETH' || s.symbol === 'JITOSOL') {
      anchorSum += 0.4 * s.ret12 + 0.6 * s.ret24;
      anchorN++;
    }
  }
  const breadthFrac = breadth / scored.length;
  const mean12 = sum12 / scored.length;
  const mean24 = sum24 / scored.length;
  const anchor = anchorN > 0 ? anchorSum / anchorN : mean12;
  // Regime score: slow breadth (above 24h EMA) plus basket/anchor drift.
  // Decisive on purpose: half-invested in a bull tape loses to buy-and-hold,
  // and dip-buying a bear tape bleeds; the gate must commit either way.
  const regime =
    1.4 * (breadthFrac - 0.5) +
    clamp(mean12 / 0.03, -1, 1) * 0.35 +
    clamp(mean24 / 0.045, -1, 1) * 0.5 +
    clamp(anchor / 0.04, -1, 1) * 0.4;
  if (regime >= 0.7) return PARAMS.exposureStrong;
  if (regime >= 0.28) return PARAMS.exposureBull;
  if (regime >= -0.22) return PARAMS.exposureNeutral;
  if (regime >= -0.72) return PARAMS.exposureWeak;
  return PARAMS.exposureBear;
}

function nextClientId(): string {
  orderCounter++;
  return 'o' + orderCounter;
}

function decide(batch: Batch): Order[] {
  if (!hello) return [];
  const warmup = hello.warmup_bars ?? 0;
  const seq = batch.seq;
  const quoteScale = hello.capital.quote_scale;
  const unit = Math.pow(10, quoteScale);
  const cash = Number(BigInt(batch.account.cash_quote_units)) / unit;
  const equity = Number(BigInt(batch.account.equity_quote_units)) / unit;
  if (!(equity > 0)) return [];

  // Current positions: qty (raw), value and cost in USDC.
  interface Pos { qtyRaw: bigint; value: number; cost: number }
  const positions = new Map<string, Pos>();
  for (const p of batch.account.positions) {
    const info = scales.get(p.symbol);
    const closes = history.get(p.symbol);
    if (!info || !closes || closes.length === 0) continue;
    const qty = Number(BigInt(p.qty)) / Math.pow(10, info.qty_scale);
    const value = qty * closes[closes.length - 1];
    positions.set(p.symbol, {
      qtyRaw: BigInt(p.qty),
      value,
      cost: Number(BigInt(p.cost_quote_units)) / unit,
    });
  }

  const orders: Order[] = [];
  const maxOrders = hello.caps.max_orders_per_bar;
  const soldNow = new Set<string>();

  // 1) Disaster stop every bar: only a position down hard from cost exits
  // outside the rebalance cadence (tight stops whipsaw at this latency).
  if (seq >= warmup) {
    for (const [symbol, pos] of positions) {
      if (pos.cost <= 0 || pos.value <= 0) continue;
      const pnl = pos.value / pos.cost - 1;
      if (pnl <= PARAMS.stopLoss && orders.length < maxOrders) {
        orders.push({ side: 'sell', client_id: nextClientId(), symbol, qty: pos.qtyRaw.toString(), max_slippage_bps: PARAMS.maxSlippageBps });
        soldNow.add(symbol);
        cooldownUntil.set(symbol, seq + PARAMS.cooldownBars);
      }
    }
    if (soldNow.size > 0 && pendingRebalanceSeq < seq + 1) {
      pendingRebalanceSeq = seq + 1;
      pendingBuyOnly = true;
    }
  }

  // 2) Scheduled / follow-up rebalance. With warm-up history the first
  // tradable bar rebalances at once; without it, wait two bars so scores have
  // something to measure, then keep a fixed cadence from that anchor.
  if (seq >= warmup && anchorSeq < 0) {
    const histLen = Math.max(0, ...Array.from(history.values()).map((a) => a.length));
    anchorSeq = histLen >= 12 ? seq : seq + 2;
  }
  const scheduled = anchorSeq >= 0 && seq >= anchorSeq && (seq - anchorSeq) % PARAMS.rebalanceEvery === 0;
  const followUp = seq === pendingRebalanceSeq;
  const buyOnly = followUp && pendingBuyOnly && !scheduled;
  if (seq < warmup || (!scheduled && !followUp)) return orders;
  if (followUp) {
    pendingRebalanceSeq = -1;
    pendingBuyOnly = false;
  }

  const scored: Scored[] = [];
  for (const info of hello.symbols) {
    const s = scoreSymbol(info.symbol);
    if (s) scored.push(s);
  }
  if (scored.length === 0) return orders;
  // Hysteresis: a held name keeps its slot unless a challenger beats it
  // clearly. Rank flips on noise are the main fee leak at this latency.
  const rankScore = (s: Scored): number => s.score + (positions.has(s.symbol) ? 0.45 : 0);
  scored.sort((a, b) => (rankScore(b) - rankScore(a)) || (a.symbol < b.symbol ? -1 : 1));

  // Smooth exposure toward the regime target so one noisy rebalance cannot
  // swing the book from cash to fully invested (or back) and pay for it twice.
  const regimeTarget = regimeExposure(scored);
  if (exposureState < 0 || buyOnly) {
    if (exposureState < 0) exposureState = regimeTarget;
  } else {
    exposureState += clamp(regimeTarget - exposureState, -PARAMS.exposureStepDown, PARAMS.exposureStepUp);
  }
  const exposure = exposureState;
  // Always the broad basket, score-tilted: concentrating into a few names
  // whipsaws at hourly latency; the regime gate, not stock-picking, is what
  // beats buy-and-hold in a falling tape, and breadth keeps up in a rising one.
  const eligible = scored.filter((s) => (cooldownUntil.get(s.symbol) ?? -1) <= seq);
  const chosen = eligible.slice(0, Math.min(PARAMS.topN, eligible.length));
  if (chosen.length === 0) return orders;

  // Target weights: score-tilted basket, capped, summing to the exposure.
  const rawWeights = chosen.map((s) => Math.exp(clamp(s.score, -1.5, 2.0) * 0.55));
  const rawSum = rawWeights.reduce((a, b) => a + b, 0);
  const targets = new Map<string, number>();
  let assigned = 0;
  for (let i = 0; i < chosen.length; i++) {
    let w = (exposure * rawWeights[i]) / rawSum;
    w = Math.min(w, PARAMS.maxWeight);
    targets.set(chosen[i].symbol, w);
    assigned += w;
  }
  // Redistribute cap leftovers to uncapped names (one pass is enough here).
  if (assigned < exposure - 0.001) {
    for (const s of chosen) {
      const w = targets.get(s.symbol) ?? 0;
      if (w < PARAMS.maxWeight - 0.001 && assigned < exposure) {
        const add = Math.min(PARAMS.maxWeight - w, exposure - assigned);
        targets.set(s.symbol, w + add);
        assigned += add;
      }
    }
  }

  const minNotional = Number(BigInt(hello.fees.min_notional_quote_units)) / unit;
  const sells: Order[] = [];
  const buys: { symbol: string; usdc: number }[] = [];

  // Sells: anything held that is not a target, or overweight vs target.
  // A buy-only follow-up never sells: it only spends proceeds that landed.
  for (const [symbol, pos] of buyOnly ? new Map<string, Pos>() : positions) {
    if (soldNow.has(symbol)) continue;
    const targetW = targets.get(symbol) ?? 0;
    const curW = pos.value / equity;
    const delta = curW - targetW;
    if (targetW === 0 ? curW > 0.008 : delta > PARAMS.minDelta) {
      const sellUsdc = targetW === 0 ? pos.value : delta * equity;
      const frac = clamp(sellUsdc / pos.value, 0, 1);
      let qtyRaw = (pos.qtyRaw * BigInt(Math.round(frac * 1_000_000))) / 1_000_000n;
      if (frac > 0.995) qtyRaw = pos.qtyRaw;
      if (qtyRaw > 0n && sellUsdc >= minNotional) {
        sells.push({ side: 'sell', client_id: nextClientId(), symbol, qty: qtyRaw.toString(), max_slippage_bps: PARAMS.maxSlippageBps });
      }
    }
  }
  // Buys: underweight targets, funded only by cash already on hand.
  for (const s of chosen) {
    if (soldNow.has(s.symbol)) continue;
    const targetW = targets.get(s.symbol) ?? 0;
    const curW = (positions.get(s.symbol)?.value ?? 0) / equity;
    const delta = targetW - curW;
    if (delta > PARAMS.minDelta || (curW === 0 && delta > 0.03)) {
      buys.push({ symbol: s.symbol, usdc: delta * equity });
    }
  }

  for (const o of sells) {
    if (orders.length < maxOrders) orders.push(o);
  }
  let cashLeft = cash * 0.995; // small buffer for fees/rounding
  // Largest buys first so cash constraint trims the smallest tilts.
  buys.sort((a, b) => b.usdc - a.usdc);
  let unfilledUsdc = 0;
  for (const b of buys) {
    if (orders.length >= maxOrders) { unfilledUsdc += b.usdc; continue; }
    const spend = Math.min(b.usdc, cashLeft);
    // No dust buys with leftover cash: a tiny fill costs a trade slot and
    // fees; leave it for the follow-up once sell proceeds have landed.
    if (spend < Math.max(minNotional, 0.015 * equity) || spend < 0.4 * b.usdc) { unfilledUsdc += b.usdc; continue; }
    const rawUnits = BigInt(Math.floor(spend * unit));
    if (rawUnits <= 0n) continue;
    orders.push({ side: 'buy', client_id: nextClientId(), symbol: b.symbol, notional_quote_units: rawUnits.toString(), max_slippage_bps: PARAMS.maxSlippageBps });
    cashLeft -= spend;
    unfilledUsdc += b.usdc - spend;
  }
  // Only if a material buy could not be funded (sell proceeds land next bar)
  // come back for one buy-only follow-up; small leftovers wait for cadence.
  if (unfilledUsdc > 0.035 * equity && sells.length > 0 && pendingRebalanceSeq < seq + 1) {
    pendingRebalanceSeq = seq + 1;
    pendingBuyOnly = true;
  }
  return orders;
}

// ---- line loop ---------------------------------------------------------------
async function main(): Promise<void> {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (trimmed === '') continue;
    const msg = JSON.parse(trimmed) as Hello | Batch | Done;
    if (msg.type === 'hello') {
      hello = msg;
      for (const s of msg.symbols) {
        scales.set(s.symbol, s);
        if (!history.has(s.symbol)) history.set(s.symbol, []);
      }
    } else if (msg.type === 'batch') {
      if (hello) {
        for (const bar of msg.bars) {
          const info = scales.get(bar.symbol);
          if (!info) continue;
          const close = Number(BigInt(bar.c)) / Math.pow(10, info.price_scale);
          if (close > 0) {
            const arr = history.get(bar.symbol) ?? [];
            arr.push(close);
            if (arr.length > 240) arr.splice(0, arr.length - 240);
            history.set(bar.symbol, arr);
          }
        }
      }
      const orders = decide(msg);
      process.stdout.write(JSON.stringify({ type: 'reply', seq: msg.seq, orders }) + '\n');
    } else if (msg.type === 'done') {
      rl.close();
      process.stdin.destroy();
      return;
    }
  }
}

await main();
